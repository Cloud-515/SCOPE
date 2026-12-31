"""检测引擎：在后台线程里跑现有流水线，只把“最新一帧结果”交给界面。

为什么不用信号把每帧都推给界面
------------------------------
检测约 15 FPS、界面刷新 30 Hz，若每帧都用队列信号推送，界面慢一点就会
积压出一大堆过期帧。这里用一个容量为 1 的 ``LatestSlot``：引擎一直算，
界面按自己的节奏取最新的一帧，永远不落后、也不阻塞检测。

为什么不用 ``ScopePipeline.run()``
----------------------------------
``run()`` 会先把整段视频的跟踪矩阵预计算一遍（88 秒的片子要等好几分钟），
命令行导出演示视频那样做没问题，但界面必须点开就出画面。所以这里自己
逐帧驱动：`tracker.update()` -> `process()` -> `render()`，数学完全一样，
只是不再预计算。
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from .alarms import AlarmThrottle
from scope.config import (Calibration, Recipe, Station, calibration_to_dict,
                          compile_plan, step_view_ids)
from scope.cycle import CycleConfig, PresenceDetector, PreRollBuffer
from scope.flow import (FlowConfig, FlowGate, FlowState, resolve_flow_window,
                        window_norm)
from scope.fsm import Step
from scope.multiview import ViewStepEvidence, fuse_step
from scope.pipeline import PipelineConfig, ScopePipeline
from scope.recording import ClipConfig, ClipRecorder
from scope.runtime import redact_url
from scope.thumbs import ThumbnailWriter, crop_for_quads, transform_quads

KEY_TO_STEP = {"corners": Step.CORNERS, "edges": Step.EDGES,
               "weld": Step.WELD, "vacuum": Step.VACUUM}


# --------------------------------------------------------------------- 快照
@dataclass
class StepView:
    """单个工步在一帧上的展示状态。"""
    id: str = ""
    key: str = ""
    name: str = ""
    detector: str = ""
    enabled: bool = True
    required: bool = True
    status: str = "wait"          # wait | ing | ok | ng | skip
    progress: float = 0.0
    detail: str = ""
    timeout_s: float = 0.0
    elapsed: float = 0.0
    started_at: float = -1.0      # 视频时间（绝对），记录时再归一化
    marked_at: float = 0.0        # 完成时刻（视频时间，绝对）
    late: bool = False             # 超时放行，仍在补做窗口
    tolerated: bool = False        # 容差到期未完成，记 NG 但整轮继续
    forced: bool = False           # 已按容差放行后续
    manual: bool = False           # 人工确认完成
    manual_by: str = ""
    manual_by_id: str = ""
    manual_reason: str = ""
    manual_reason_code: str = ""
    manual_shift: str = ""
    manual_shift_id: str = ""
    manual_at: float = 0.0         # 人工确认时刻（视频时间，绝对）
    source: str = ""               # 多视角：确认该步的视角（items 融合为逗号列表）
    fusion: str = "primary"
    assigned_views: list = field(default_factory=list)
    view_evidence: dict = field(default_factory=dict)


def cycle_concluded(steps) -> bool:
    """本轮是否有工步给出结论：OK / NG / 超时放行 / 人工确认。

    只“进入 ing”不算——顺序态里第一个工步解锁后立刻就是 ing，
    用它判断会把每次点开始都当成正式一件。
    """
    for view in steps or []:
        if not bool(getattr(view, "enabled", True)):
            continue
        if (str(getattr(view, "status", "")) in ("ok", "ng")
                or bool(getattr(view, "tolerated", False))
                or bool(getattr(view, "forced", False))
                or bool(getattr(view, "manual", False))):
            return True
    return False


@dataclass
class ViewSnapshot:
    """单路相机的实时展示状态。"""
    id: str = ""
    name: str = ""
    canvas: object = None
    rect: object = None
    fps: float = 0.0
    track_ok: bool = True
    inliers: int = 0
    points: int = 0
    track_scale: float = 1.0
    track_angle: float = 0.0
    stale: bool = False
    age_s: float = 0.0
    failed: str = ""
    marked: int = 0
    rings: int = 0
    vacuum_cov: float = 0.0
    fg_ratio: float = 0.0
    marker_state: str = ""
    marker_rms: float = 0.0
    marker_ids: tuple = ()
    marker_tip: tuple | None = None
    marker_stable: bool = False
    marker_corner_window: bool = False
    marker_samples: int = 0
    marker_t_std: float = 0.0
    marker_r_std: float = 0.0
    marker_dwell_s: float = 0.0
    marker_tip_stable: bool = False
    marker_tip_dev: float = 0.0
    timings: dict = field(default_factory=dict)
    recording: bool = False
    clip_name: str = ""


@dataclass
class LiveSnapshot:
    t: float = 0.0
    frame_no: int = 0
    fps: float = 0.0
    steps: list = field(default_factory=list)
    current_key: str = ""
    finished: bool = False
    cycle_time: float = 0.0
    cycle_t0: float = 0.0          # 本轮第一个工步开始的视频时间
    marked: int = 0
    rings: int = 0
    vacuum_cov: float = 0.0
    fg_ratio: float = 0.0
    heat_active: bool = False
    marker_state: str = ""
    marker_rms: float = 0.0
    marker_ids: tuple = ()
    marker_tip: tuple | None = None
    marker_stable: bool = False
    marker_corner_window: bool = False
    marker_samples: int = 0
    marker_t_std: float = 0.0
    marker_r_std: float = 0.0
    marker_dwell_s: float = 0.0
    marker_tip_stable: bool = False
    marker_tip_dev: float = 0.0
    inliers: int = 0
    points: int = 0
    track_ok: bool = True
    track_scale: float = 1.0
    track_angle: float = 0.0
    timings: dict = field(default_factory=dict)
    recording: bool = False
    clip_name: str = ""
    trigger_mode: str = "manual"
    armed: bool = True
    canvas: object = None          # 原帧 + 叠加层（BGR）
    rect: object = None            # 工件平面矫正视图（BGR）
    views: list = field(default_factory=list)   # list[ViewSnapshot]
    # ---- 流向分件门控（非 flow 模式保持默认） ----
    gate_state: str = ""
    gate_detail: str = ""
    gate_ready: bool = False
    gate_present: bool = False
    gate_arrived: bool = False
    gate_dir_ok: bool = False
    gate_area: float = 0.0
    gate_window: tuple = (0, 0, 0, 0)
    gate_window_norm: tuple = (0.0, 0.0, 0.0, 0.0)
    gate_crop: object = None


class LatestSlot:
    """容量为 1 的结果槽：只保留最新一帧，供界面按自己节奏取。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snap: LiveSnapshot | None = None

    def put(self, snap: LiveSnapshot) -> None:
        with self._lock:
            self._snap = snap

    def take(self) -> LiveSnapshot | None:
        with self._lock:
            snap, self._snap = self._snap, None
            return snap

    def has_pending(self) -> bool:
        with self._lock:
            return self._snap is not None


# --------------------------------------------------------------------- 引擎
@dataclass
class EngineView:
    """一个相机视角的运行时对象。"""
    id: str
    name: str
    camera: object
    calib_view: object
    pipe: object
    source_desc: str
    is_live: bool = False
    required: bool = True
    assigned_steps: set = field(default_factory=set)
    detector_whitelist: set = field(default_factory=set)
    failed: str = ""

    @property
    def blocking_required(self) -> bool:
        """只有“必需且确实分配了工步”的视角才阻塞开件/触发 view_lost。"""
        return bool(self.required and self.assigned_steps)

    def info(self) -> dict:
        return {
            "id": self.id, "name": self.name,
            "size": tuple(getattr(self.pipe, "size", (0, 0))),
            "fps": float(getattr(self.pipe, "fps", 0.0) or 0.0),
            "total": int(getattr(self.pipe, "total", 0) or 0),
            "ref_index": int(getattr(self.pipe, "ref_frame_index", 0) or 0),
            "roi": self.pipe.roi.info() if hasattr(self.pipe, "roi") else "",
            "live": bool(self.is_live),
            "required": bool(self.required),
            "blocking_required": self.blocking_required,
            "camera": getattr(self.pipe, "camera_status", {}),
            "source": self.source_desc,
            "assigned_steps": sorted(self.assigned_steps),
            "calibration_camera": getattr(self.calib_view, "camera_id", ""),
            "reference_image": getattr(self.calib_view, "reference_image", ""),
        }


def _camera_settings(cam) -> dict:
    return {
        "source": str(cam.source),
        "device_index": int(cam.device_index),
        "rtsp": str(cam.rtsp or ""),
        "width": int(cam.width),
        "height": int(cam.height),
        "fps": float(cam.fps),
        "lock_exposure": bool(cam.lock_exposure),
        "exposure": float(cam.exposure),
        "lock_white_balance": bool(cam.lock_white_balance),
        "mono": bool(getattr(cam, "mono", False)),
        "backend": str(getattr(cam, "backend", "auto") or "auto"),
        "fourcc": str(getattr(cam, "fourcc", "") or ""),
        "buffer_size": int(getattr(cam, "buffer_size", 1) or 1),
        "hik_serial": str(getattr(cam, "hik_serial", "") or ""),
        "exposure_us": float(getattr(cam, "exposure_us", 8000.0) or 0.0),
        "gain_db": float(getattr(cam, "gain_db", 0.0) or 0.0),
        "color_r_gain": float(getattr(cam, "color_r_gain", 1.0) or 1.0),
        "color_g_gain": float(getattr(cam, "color_g_gain", 1.0) or 1.0),
        "color_b_gain": float(getattr(cam, "color_b_gain", 1.0) or 1.0),
        "trigger_mode": str(getattr(cam, "trigger_mode", "continuous") or "continuous"),
    }


class EnginePipeline:
    """工位 + 配方 + 标定 -> 一条或多条可按帧驱动的流水线。

    多相机时 ``views`` 每路一套独立 cap/tracker/检测器；``pipe`` 仍指向
    主视角，保证诊断、配置台试跑和旧工具只读 ``pipe`` 的路径不破坏。
    """

    def __init__(self, station: Station, recipe: Recipe, calib: Calibration,
                 hud_flags: dict | None = None) -> None:
        self.station = station
        self.recipe = recipe
        self.calib = calib
        self.views: dict[str, EngineView] = {}
        self.cfgs: dict[str, PipelineConfig] = {}

        cams = station.enabled_cameras() or [station.camera]
        primary_cam = station.primary_camera()
        primary_id = str(primary_cam.id)
        if primary_id not in {str(c.id) for c in cams}:
            cams = [primary_cam] + list(cams)
        plan = compile_plan(recipe)
        assigned: dict[str, set] = {}
        for p in plan:
            # 与预检共用同一套解析：显式 views → 工位主相机
            for vid in step_view_ids(p, calib, primary_id):
                assigned.setdefault(vid, set()).add(p.id)

        # 四角工步的完成条件从配方读：count_changed need=3 表示 4 个角中 3 个
        # 稳定判出“已拆”即可完成（现场某个角被工具/手挡住时不会一直卡住）。
        corner_need = 4
        for s in recipe.steps:
            if s.step_key() == "corners" and s.complete.mode == "count_changed":
                corner_need = max(1, min(4, int(round(float(s.complete.need)))))
                break
        step_names = {s.step_key(): s.display_name(i)
                      for i, s in enumerate(recipe.steps, start=1) if s.enabled}

        for cam in cams:
            vid = str(cam.id)
            cv = calib.view(vid)
            if cv is None:
                raise SystemExit(
                    f"相机 {vid} 在标定 {calib.id} 里没有对应视角；"
                    f"请在标定中为相机 {vid} 画好检测区域")
            steps = set(assigned.get(vid, set()))
            detectors = {p.detector for p in plan if p.id in steps}
            src = cam.resolved_source()
            is_live = cam.source in ("device", "rtsp", "hik")
            if cam.source == "device":
                source_desc = f"实时相机 {vid} #{cam.device_index}"
            elif cam.source == "rtsp":
                source_desc = f"{vid} {redact_url(cam.rtsp) or 'RTSP(未填地址)'}"
            elif cam.source == "hik":
                source_desc = (f"海康相机 {vid} "
                               f"{getattr(cam, 'hik_serial', '') or '未填序列号'}")
            else:
                source_desc = f"{vid} {src}"
            if bool(getattr(cam, "mono", False)):
                source_desc += " · 黑白"
            marker_cfg = dict(getattr(cam, "marker", {}) or {})
            if marker_cfg:
                # 内参是相机属性，标记参数在 marker 块里；合并后交给流水线。
                marker_cfg.setdefault(
                    "intrinsics", str(getattr(cam, "intrinsics", "") or ""))
                marker_cfg.setdefault(
                    "hfov_deg", float(getattr(cam, "hfov_deg", 60.0) or 60.0))
            cfg = PipelineConfig(
                video=str(src) if not is_live else "",
                source=src,
                roi_data=cv.to_roi_dict(),
                detector_params=recipe.detector_params(),
                step_plan=plan,
                corner_need=corner_need,
                tracking={k: v for k, v in vars(station.tracking).items()},
                hud_flags=hud_flags or {},
                step_names=step_names,
                ref_time=cv.reference_time,
                camera_settings=_camera_settings(cam),
                stride=max(1, int(recipe.runtime.stride)),
                strict=bool(recipe.runtime.strict),
                warmup_frames=int(recipe.runtime.warmup_frames),
                weld_unlock_fallback_s=float(recipe.runtime.weld_unlock_fallback_s),
                vac_start_ratio=float(recipe.runtime.vac_start_ratio),
                view_id=vid,
                assigned_steps=tuple(sorted(steps)),
                detector_whitelist=tuple(sorted(detectors)),
                reference_image=str(getattr(cv, "reference_image", "") or ""),
                multi_view=len(cams) > 1,
                mono=bool(getattr(cam, "mono", False)),
                marker=marker_cfg,
            )
            try:
                pipe = ScopePipeline(cfg)
            except ValueError as exc:
                raise SystemExit(f"相机 {vid} 的检测区域配置无效：{exc}") from exc
            self.cfgs[vid] = cfg
            self.views[vid] = EngineView(
                id=vid, name=str(cam.name or vid), camera=cam,
                calib_view=cv, pipe=pipe, source_desc=source_desc,
                is_live=is_live, required=bool(getattr(cam, "required", True)),
                assigned_steps=steps, detector_whitelist=detectors,
            )

        self.primary_id = primary_id if primary_id in self.views else next(iter(self.views))
        self.primary = self.views[self.primary_id]
        self.pipe = self.primary.pipe
        self.cfg = self.cfgs[self.primary_id]
        self.is_live = any(v.is_live for v in self.views.values())
        if len(self.views) == 1:
            self.source_desc = self.primary.source_desc
        else:
            self.source_desc = (f"多相机 {len(self.views)} 路：" +
                                " / ".join(f"{v.id} {v.name}"
                                           for v in self.views.values()))

    # -------------------------------------------------------------- 驱动
    def start_index(self) -> int:
        # 文件源从视频开头播放：四角拆装发生在标定参考帧之前（参考视频 8~14s），
        # 从参考帧开始会把 s1 整段跳过。参考帧仍用于标定和跟踪模板。
        return 0

    def seek(self, index: int, view_id: str | None = None) -> None:
        views = [self.views[view_id]] if view_id else list(self.views.values())
        for v in views:
            if not v.is_live:
                v.pipe.cap.set(cv2.CAP_PROP_POS_FRAMES, index)

    def read(self, view_id: str | None = None,
             timeout: float | None = None) -> tuple[bool, object]:
        v = self.views[view_id] if view_id else self.primary
        cap = v.pipe.cap
        if timeout is not None and getattr(cap, "is_hik", False):
            return cap.read(timeout=timeout)
        return cap.read()

    def reopen_view(self, view_id: str | None = None) -> str:
        """实时相机断流/掉线后释放旧设备并重新打开，返回结果说明。"""
        v = self.views[view_id] if view_id else self.primary
        return v.pipe.reopen_capture()

    def track(self, frame, view_id: str | None = None):
        v = self.views[view_id] if view_id else self.primary
        return v.pipe.tracker.update(frame)

    def detect(self, frame, t: float) -> dict:
        m = self.pipe.tracker.frame_to_ref_matrix()
        rect, cst, est, rst, state, vac_cov = self.pipe.process(frame, m, t)
        return {"rect": rect, "corners": cst, "edges": est, "rings": rst,
                "state": state, "vac_cov": vac_cov,
                "inliers": getattr(self.pipe.tracker, "fail_streak", 0)}

    def detect_view(self, view_id: str, frame, t: float,
                    active_steps: set | None = None):
        v = self.views[view_id]
        return v.pipe.process_view(frame, t, active_steps=active_steps)

    def set_active_steps(self, view_id: str, step_ids) -> None:
        v = self.views.get(view_id)
        if v is not None:
            v.pipe.set_active_steps(step_ids)

    def render(self, frame, detected, fps: float = 0.0, extra: str = "",
               state=None, view_id: str | None = None,
               draw_panel: bool = True, copy: bool = True) -> np.ndarray:
        v = self.views[view_id] if view_id else self.primary
        if getattr(v.pipe, "mono", False):
            extra = (extra + " · 黑白").strip(" ·")
        panel_state = None if not draw_panel else (
            detected["state"] if state is None else state)
        return v.pipe.render(frame, detected["rect"], detected["corners"],
                             detected["edges"], detected["rings"],
                             panel_state, fps, extra, copy=copy)

    def reset_cycle(self, view_id: str | None = None) -> None:
        views = [self.views[view_id]] if view_id else list(self.views.values())
        for v in views:
            v.pipe.reset_cycle()

    def view_infos(self) -> list[dict]:
        return [v.info() for v in self.views.values()]



class DetectEngine(QThread):
    """后台检测线程。"""

    ready = Signal(dict)                 # 启动完成（含视频/标定信息）
    failed = Signal(str)                 # 启动或运行失败
    finishedCycle = Signal(dict)         # 一轮播放结束
    cycleDone = Signal(dict)             # 工件本轮完成（含摘要 + 信号采样）
    cycleAborted = Signal(dict)          # 中途停止/视频结束未完成
    manualConfirmResult = Signal(dict)   # 人工确认是否真正写入工步（下一帧回执）
    alarm = Signal(str, str)             # level(critical|warning|info), 文案
    alarmEvent = Signal(dict)            # 带 kind 的结构化报警（设置页按类型过滤）
    logLine = Signal(str)                # 状态栏文本
    clipEvent = Signal(dict)             # 逐件录像状态（saved/failed/truncated）

    def __init__(self, station: Station, recipe: Recipe, calib: Calibration,
                 app_cfg: dict | None = None, clip_root: str | Path | None = None,
                 parent=None) -> None:
        super().__init__(parent)
        self.station = station
        self.recipe = recipe
        self.calib = calib
        self.app_cfg = app_cfg or {}
        out_cfg = self.app_cfg.get("output") or {}
        self._record_enabled = bool(out_cfg.get("record", False))
        self._out_dir = str(out_cfg.get("dir", "out") or "out")
        self._out_scale = float(out_cfg.get("out_scale", 1.0) or 1.0)
        self._writer = None
        self._writer_size = None
        self._record_path = ""
        self.slot = LatestSlot()
        self._stop = False
        self._pause = False
        self.loop = False
        # 不再因界面未取走上一帧而复用旧画布：宁可多花 ~6ms 渲染，也保证
        # 每次交给界面/录像的画布与状态都是同一帧（图码框不会滞后）。
        self._skip_render_when_busy = False
        live_cfg = (self.app_cfg.get("live") or {})
        overlay = (live_cfg.get("overlay") or {})
        self._display = {"zones": bool(overlay.get("zones", True)),
                         "rings": bool(overlay.get("rings", True)),
                         "labels": bool(overlay.get("labels", True)),
                         "panel": bool(overlay.get("panel", True)),
                         "heat": bool(overlay.get("heat", True))}
        self._view = str(live_cfg.get("view", "raw"))
        self._timings: deque = deque(maxlen=30)
        self._alarmed: set = set()
        self._last_canvas = None      # 背压时沿用的上一帧画面，避免槽里出现空画布
        self._last_view_canvases: dict = {}
        self._view_evidence: dict = {}   # step_id -> 多视角融合证据（记录用）
        mv_cfg = self.app_cfg.get("multi_view") or {}
        self._stale_after_s = float(mv_cfg.get("stale_after_s", 1.0) or 1.0)
        self._start_wait_alarm_s = float(mv_cfg.get("start_wait_alarm_s", 5.0) or 5.0)
        self._view_lost_abort_s = float(mv_cfg.get("view_lost_abort_s", 5.0) or 5.0)
        self._start_wait_since: float | None = None
        self._start_wait_alarmed = False
        self._view_lost_since: float | None = None
        # ---- 实时取流看门狗：断流自动重启取流/重开相机（不结束本次检测） ----
        self._live_rec: dict[str, dict] = {}
        # ---- 逐件录像（旁路，一帧都不参与判定） ----
        self._clip_cfg = ClipConfig.from_dict(out_cfg.get("clip") or {})
        self._clip_root = Path(clip_root) if clip_root else None
        self._clips: dict[str, ClipRecorder] = {}
        self._clip_states: dict[str, dict] = {}
        self._clip: ClipRecorder | None = None     # 主视角兼容引用
        self._record_id = ""
        self._clip_rel = ""
        self._clip_path: Path | None = None
        self._clip_t0 = 0.0
        self._clip_finish_t: float | None = None
        self._clip_closed = True
        self._clip_keep = True
        self._cycle_index = 0
        self._fps_est = 15.0
        # ---- 运行期完整诊断录像 + 逐帧日志（旁路，不影响判定） ----
        diag_cfg = dict(out_cfg.get("diag") or {})
        self._diag_enabled = bool(diag_cfg.get("enabled", False))
        self._diag_fps = max(1.0, float(diag_cfg.get("fps", 30.0) or 30.0))
        self._diag_cfg = ClipConfig(
            enabled=True, policy="all",
            scale=float(diag_cfg.get("scale", 0.5) or 0.5),
            fps=self._diag_fps,
            codec=str(diag_cfg.get("codec", "auto") or "auto"),
            crf=int(diag_cfg.get("crf", 24) or 24),
            preset=str(diag_cfg.get("preset", "veryfast") or "veryfast"),
            threads=int(diag_cfg.get("threads", 2) or 2),
            post_roll_s=0.0,
            max_clip_s=float(diag_cfg.get("max_s", 900.0) or 900.0),
            max_clip_mb=float(diag_cfg.get("max_mb", 2000.0) or 2000.0),
            queue_size=int(diag_cfg.get("queue_size", 60) or 60),
            view="canvas",
            min_free_gb=float(diag_cfg.get("min_free_gb", 2.0) or 2.0))
        self._diag_rec: ClipRecorder | None = None
        self._diag_token = ""
        self._diag_fh = None
        self._diag_log_path: Path | None = None
        self._diag_video_path: Path | None = None
        self._diag_t0: float | None = None
        self._diag_seq_prev: int | None = None
        self._diag_loop_prev: float | None = None
        self._diag_stats: dict = {}
        self._diag_events: list = []
        self._canvas_frame_no = -1
        # ---- 分件：人工 / HTTP 外触发 / 空场自动 / 流向自动 ----
        self._cycle_cfg = CycleConfig.from_dict(self.app_cfg.get("cycle") or {})
        cams = station.enabled_cameras() or [station.camera]
        self._live = any(str(getattr(c, "source", "")) in ("device", "rtsp")
                         for c in cams)
        # 文件源默认按“一段视频=一件”；flow 例外，用于一段视频多产品/离线复判
        self._mode = (self._cycle_cfg.mode
                      if (self._live or self._cycle_cfg.mode == "flow")
                      else "manual")
        self._armed = self._mode == "manual"
        self._trigger_start = False
        self._trigger_end = False
        self._reset_pending = False
        self._presence = None
        if self._mode == "auto_empty":
            self._presence = PresenceDetector(
                self._cycle_cfg.empty_ref, self._cycle_cfg.empty_diff,
                self._cycle_cfg.present_frames, self._cycle_cfg.absent_frames)
        # ---- 流向分件门控：产品到位前不计检测证据 ----
        self._flow_gate: FlowGate | None = None
        self._flow_state: FlowState | None = None
        self._flow_gate_view = ""
        self._evidence_enabled = self._mode != "flow"
        self._flow_arrive_t = 0.0
        self._flow_depart_t = 0.0
        self._flow_events: list[dict] = []
        self._flow_dir_warned = False
        self._pre_roll = None
        if (self._live and self._clip_cfg.enabled and self._clip_root is not None
                and self._cycle_cfg.pre_roll_s > 0):
            self._pre_roll = PreRollBuffer(
                self._cycle_cfg.pre_roll_s, self._cycle_cfg.pre_roll_fps, 0.25)
        rec_cfg = self.app_cfg.get("records") or {}
        self._records_operator = str(rec_cfg.get("operator") or "").strip()
        self._records_shift = str(rec_cfg.get("shift") or "").strip()
        self._records_operator_id = ""
        self._records_shift_id = ""
        # ---- 工步确认帧缩略图（默认关闭；不参与判定） ----
        thumb_cfg = dict(rec_cfg.get("thumbnails") or {})
        self._thumb_enabled = bool(thumb_cfg.get("enabled", False))
        self._thumb_step_px = max(80, int(thumb_cfg.get("step_px", 200) or 200))
        self._thumb_item_px = max(64, int(thumb_cfg.get("item_px", 160) or 160))
        self._thumb_quality = max(40, min(95, int(thumb_cfg.get("quality", 80) or 80)))
        self._thumb_max = max(1, int(thumb_cfg.get("max_per_cycle", 40) or 40))
        self._thumb_ng_full = bool(thumb_cfg.get("ng_full_frame", True))
        self._thumb_writer = (ThumbnailWriter(log=self.logLine.emit)
                              if self._thumb_enabled else None)
        self._thumbs_taken: set[str] = set()
        self._step_thumbs: dict[str, dict] = {}
        self._step_defs = {str(s.id): s for s in recipe.steps}
        # ---- 报警冷却（默认 0=关闭；只影响提示/记录合并，不影响判定） ----
        alarm_cfg = self.app_cfg.get("alarm") or {}
        self._alarm_throttle = AlarmThrottle(
            cooldown_s=float(alarm_cfg.get("cooldown_s", 0.0) or 0.0),
            repeat_notice_s=float(alarm_cfg.get("repeat_notice_s", 30.0) or 0.0),
            critical_bypass=bool(alarm_cfg.get("critical_bypass", True)))
        self._alarm_entries: dict[str, dict] = {}
        self._cycle_operator = ""
        self._cycle_operator_id = ""
        self._cycle_shift = ""
        self._cycle_shift_id = ""
        try:
            self._max_total_gb = float(rec_cfg.get("max_total_gb", 0.0) or 0.0)
        except (TypeError, ValueError):
            self._max_total_gb = 0.0
        self._last_disk_check = -1e9
        self._bytes_cache_t = -1e9
        self._bytes_cache = 0
        self._disk_alarm = ""
        self._last_t = 0.0
        # 每条记录自带当轮配方/标定/工位快照，换配置后历史记录仍可完整复现
        try:
            self._recipe_snapshot = asdict(recipe)
            self._calibration_snapshot = calibration_to_dict(calib)
            station_snap = asdict(station)
            for cam_snap in (station_snap.get("cameras") or []):
                if isinstance(cam_snap, dict) and cam_snap.get("rtsp"):
                    cam_snap["rtsp"] = redact_url(cam_snap["rtsp"])
            cam_snap = station_snap.get("camera")
            if isinstance(cam_snap, dict) and cam_snap.get("rtsp"):
                cam_snap["rtsp"] = redact_url(cam_snap["rtsp"])
            self._station_snapshot = station_snap
        except Exception:
            self._recipe_snapshot = {}
            self._calibration_snapshot = {}
            self._station_snapshot = {}
        # ---- 记录用旁路状态（不参与判定） ----
        self._cycle_active = False
        self._run_pipe = None
        self._run_view_pool = None
        self._run_frames = 0
        self._run_t0 = 0.0
        self._run_finalized = False
        self._cycle_emitted = False
        self._cycle_t0 = 0.0
        self._cycle_anchor = 0.0
        self._cycle_start_wall = ""
        self._cycle_signals: list[dict] = []
        self._cycle_alarms: list[dict] = []
        self._last_sample_t = -1e9
        self._cycle_over_alarmed = False
        self._last_state = None
        self._last_steps: list[StepView] = []
        self._next_cycle = False
        self._manual_lock = threading.Lock()
        self._manual_cmds: list[dict] = []

    # ------------------------------------------------------------ 外部控制
    def set_view(self, view: str) -> None:
        self._view = view

    def set_records_identity(self, operator: str = "", shift: str = "",
                             operator_id: str = "", shift_id: str = "") -> None:
        """更新“下一轮”记录的操作员/班次；当前已开件的轮次保持开始时的值。"""
        self._records_operator = str(operator or "").strip()
        self._records_shift = str(shift or "").strip()
        self._records_operator_id = str(operator_id or "").strip()
        self._records_shift_id = str(shift_id or "").strip()

    def cycle_identity(self) -> dict:
        """当前本件的身份；没有进行中的件时返回下一轮默认值。"""
        active = bool(self._cycle_active)
        return {
            "active": active,
            "record_id": self._record_id if active else "",
            "operator": (self._cycle_operator if active
                         else self._records_operator),
            "operator_id": (self._cycle_operator_id if active
                            else self._records_operator_id),
            "shift": (self._cycle_shift if active
                      else self._records_shift),
            "shift_id": (self._cycle_shift_id if active
                         else self._records_shift_id),
        }

    def view(self) -> str:
        return self._view

    def set_display(self, **flags) -> None:
        self._display.update({k: bool(v) for k, v in flags.items() if v is not None})

    def display(self) -> dict:
        return dict(self._display)

    def pause(self, value: bool = True) -> None:
        self._pause = value

    def is_paused(self) -> bool:
        return self._pause

    def stop(self) -> None:
        self._stop = True
        self._pause = False

    def next_cycle(self) -> None:
        """请求结束当前工件并从头开始下一件（只对实时相机有意义）。"""
        self._next_cycle = True

    def confirm_step(self, step_id: str, reason: str, operator: str,
                     shift: str = "", *, operator_id: str = "",
                     shift_id: str = "", reason_code: str = "") -> str:
        """人工确认某工步完成；命令排队到检测线程，下一帧生效。

        返回请求 ID（空字符串表示参数不合法/未入队）。真正是否写入工步，
        由 ``manualConfirmResult`` 在下一帧回执。
        """
        step_id = str(step_id or "").strip()
        reason = str(reason or "").strip()[:200]
        operator = str(operator or "").strip()[:64]
        shift = str(shift or "").strip()[:64]
        if not step_id or not reason or not operator:
            return ""
        request_id = uuid.uuid4().hex[:8]
        with self._manual_lock:
            self._manual_cmds.append({
                "request_id": request_id,
                "step_id": step_id,
                "reason": reason,
                "operator": operator,
                "operator_id": str(operator_id or "").strip()[:64],
                "shift": shift,
                "shift_id": str(shift_id or "").strip()[:64],
                "reason_code": str(reason_code or "").strip()[:64],
            })
            self._manual_cmds = self._manual_cmds[-10:]
        return request_id

    def _manual_result(self, cmd: dict, ok: bool, message: str,
                       step_name: str = "", at_s: float | None = None) -> dict:
        rel = (round(max(0.0, float(at_s)), 3) if at_s is not None
               else round(max(0.0, float(self._last_t or 0.0) -
                              float(self._cycle_t0 or 0.0)), 3))
        return {
            "ok": bool(ok),
            "request_id": str(cmd.get("request_id") or ""),
            "record_id": self._record_id,
            "step_id": str(cmd.get("step_id") or ""),
            "step_name": step_name,
            "operator": str(cmd.get("operator") or ""),
            "operator_id": str(cmd.get("operator_id") or ""),
            "shift": str(cmd.get("shift") or ""),
            "shift_id": str(cmd.get("shift_id") or ""),
            "reason": str(cmd.get("reason") or ""),
            "reason_code": str(cmd.get("reason_code") or ""),
            "at_s": round(rel, 3),
            "message": message,
        }

    def _drain_manual(self, pipe, t_frame: float) -> None:
        with self._manual_lock:
            commands = self._manual_cmds
            self._manual_cmds = []
        if not commands:
            return
        rel = max(0.0, float(t_frame) - float(self._cycle_t0 or 0.0))
        if not self._cycle_active:
            for cmd in commands:
                message = "当前没有进行中的工件"
                self.logLine.emit(f"人工确认失败：{message}")
                self.manualConfirmResult.emit(
                    self._manual_result(cmd, False, message, at_s=rel))
            return
        seq = getattr(getattr(pipe, "pipe", None), "seq", None)
        if seq is None:
            for cmd in commands:
                message = "当前配方没有工步顺序状态"
                self.logLine.emit(f"人工确认失败：{message}")
                self.manualConfirmResult.emit(
                    self._manual_result(cmd, False, message, at_s=rel))
            return
        for cmd in commands:
            step_id = str(cmd.get("step_id") or "")
            reason = str(cmd.get("reason") or "")
            operator = str(cmd.get("operator") or "")
            shift = str(cmd.get("shift") or "")
            stat = seq.steps.get(step_id)
            step_name = str(getattr(stat, "name", "") or step_id)
            ok = seq.confirm(
                step_id, reason, operator, t_frame, shift,
                operator_id=str(cmd.get("operator_id") or ""),
                shift_id=str(cmd.get("shift_id") or ""),
                reason_code=str(cmd.get("reason_code") or ""))
            if not ok:
                message = "工步不存在/已完成/已超时"
                self.logLine.emit(f"人工确认忽略：{step_name} · {message}")
                self.manualConfirmResult.emit(
                    self._manual_result(cmd, False, message, step_name,
                                        at_s=rel))
                continue
            # 用步骤名而不是 step_id：这是报警中心/追溯里唯一的一条人工确认记录
            text = f"人工确认完成：{step_name}"
            if operator:
                text += f" · {operator}"
            if shift:
                text += f" · {shift}"
            if reason:
                text += f" · {reason}"
            self.logLine.emit(text)
            self._cycle_alarms.append({
                "t": round(float(t_frame), 3), "t_rel": round(rel, 3),
                "record_id": self._record_id,
                "level": "info", "kind": "manual_confirm", "text": text})
            self.alarmEvent.emit({
                "t": float(t_frame), "t_rel": rel, "level": "info",
                "kind": "manual_confirm", "text": text,
                "record_id": self._record_id, "step_id": step_id,
                "step_name": step_name,
                "operator": operator, "operator_id": cmd.get("operator_id", ""),
                "shift": shift, "shift_id": cmd.get("shift_id", ""),
                "reason": reason, "reason_code": cmd.get("reason_code", "")})
            self.manualConfirmResult.emit(
                self._manual_result(
                    cmd, True,
                    " · ".join(x for x in (operator, shift, reason) if x),
                    step_name, at_s=rel))

    # ------------------------------------------------------------ 分件触发
    def trigger_start(self) -> tuple[bool, str]:
        """外部触发“工件就位/开始本件”。"""
        if not self.isRunning():
            return False, "检测未运行"
        if self._mode == "flow":
            return False, "流向分件由“完整到位”自动建件，不接受外部开始触发"
        if self._cycle_active:
            return False, "当前件仍在进行中"
        self._armed = True
        self._trigger_start = True
        self._reset_pending = True
        return True, "已收到开始触发，等待下一帧建件"

    def trigger_end(self) -> tuple[bool, str]:
        """外部触发“本件结束”。"""
        if not self.isRunning():
            return False, "检测未运行"
        if not self._cycle_active:
            return False, "当前没有进行中的件"
        self._trigger_end = True
        return True, "已收到结束触发，正在收尾"

    def fallback_manual(self, reason: str = "") -> None:
        """外触发/流向门控不可用时退回人工分件，避免产线停住。"""
        if self._mode != "manual":
            self.logLine.emit(
                f"{reason or '外触发不可用'}，已退回人工分件")
            self._mode = "manual"
            self._armed = True
            self._reset_pending = True
            self._set_evidence(True)
        self._flow_dir_warned = False

    def cycle_status(self) -> dict:
        videos = []
        for vid, state in self._clip_states.items():
            videos.append({"camera_id": vid,
                           "file": str(state.get("file") or ""),
                           "status": str(state.get("status") or ""),
                           "recording": not state.get("closed")})
        return {
            "mode": self._mode,
            "armed": bool(self._armed),
            "active": bool(self._cycle_active),
            "finished": bool(self._cycle_emitted),
            "t": round(float(self._last_t), 3),
            "record_id": self._record_id,
            "video": self._clip_rel,
            "videos": videos,
            "recording": bool(self._record_id and not self._clip_closed),
            "gate": (self._flow_gate.status()
                     if self._flow_gate is not None else {}),
        }

    @property
    def trigger_mode(self) -> str:
        return self._mode

    def build_pipeline(self) -> EnginePipeline:
        return EnginePipeline(self.station, self.recipe, self.calib,
                              hud_flags={"panel": self._display["panel"],
                                         "show_rings": self._display["rings"],
                                         "show_zones": self._display["zones"],
                                         "show_labels": self._display["labels"]})

    # ------------------------------------------------------ 流向分件门控
    def _set_evidence(self, enabled: bool,
                      pipe: EnginePipeline | None = None) -> None:
        """统一切换各路视角的“完成证据累计”。"""
        self._evidence_enabled = bool(enabled)
        target = pipe or getattr(self, "pipe", None)
        if target is None:
            return
        for view in getattr(target, "views", {}).values():
            setter = getattr(getattr(view, "pipe", None),
                             "set_evidence_enabled", None)
            if callable(setter):
                try:
                    setter(self._evidence_enabled)
                except Exception:
                    pass

    def _build_flow_gate(self, pipe: EnginePipeline) -> FlowGate | None:
        """按配置/标定解析检测窗并加载空场基准；失败保留门控供采集用。"""
        if str(self._cycle_cfg.mode) != "flow":
            self._flow_gate = None
            return None
        cfg = self._cycle_cfg.flow
        gate_view = str(cfg.gate_view or pipe.primary_id)
        if gate_view not in pipe.views:
            self.logLine.emit(
                f"流向门控视角 {gate_view} 不存在，改用主视角 {pipe.primary_id}")
            gate_view = pipe.primary_id
        view = pipe.views[gate_view]
        frame_size = tuple(getattr(view.pipe, "size", (0, 0)) or ())
        if len(frame_size) != 2 or min(frame_size) <= 0:
            frame_size = tuple(getattr(view.pipe.roi, "frame_size", (1920, 1080)))
        window = resolve_flow_window(view.pipe.roi, frame_size, cfg)
        gate = FlowGate(cfg, window, ref=cfg.ref, frame_size=frame_size)
        self._flow_gate = gate
        self._flow_gate_view = gate_view
        self._flow_state = None
        if gate.ready:
            self.logLine.emit(
                f"流向门控：{gate_view} 检测窗 {window[2]}x{window[3]}"
                f"@({window[0]},{window[1]})，方向 {cfg.window_label()}")
        else:
            self.logLine.emit(f"流向门控不可用：{gate.error}")
        return gate

    def _update_flow_gate(self, pipe: EnginePipeline, frames: dict,
                          t: float) -> None:
        """检测前更新门控：原始帧、固定检测窗，不依赖 tracker。"""
        gate = self._flow_gate
        if gate is None:
            return
        gate_frame = frames.get(self._flow_gate_view)
        if gate_frame is None:
            return
        try:
            state = gate.update(gate_frame, t)
        except Exception as exc:                    # 门控异常不能停线
            self.logLine.emit(f"流向门控异常：{exc}，已退回人工分件")
            self._emit_alarm("critical", "flow_error",
                             f"流向门控异常：{exc}", t)
            self.fallback_manual("流向门控异常")
            self._set_evidence(True, pipe)
            return
        self._flow_state = state
        if self._mode == "flow":
            self._apply_flow_state(pipe, state, t)
        elif state.event:
            self._flow_events.append({
                "t": round(float(t), 3), "kind": state.event,
                "text": state.detail,
            })

    def _apply_flow_state(self, pipe: EnginePipeline, state: FlowState,
                          t: float) -> None:
        event = str(state.event or "")
        if event == "wrong_direction" or (
                state.direction_wrong and event == "arrive"):
            if not getattr(self, "_flow_dir_warned", False):
                self._flow_dir_warned = True
                self._emit_alarm(
                    "warning", "flow_wrong_direction",
                    f"产品运动方向不符：{state.detail or '与配置方向不一致'}；"
                    "本件不建件，确认空场后重新来料", t)
                self._flow_events.append({
                    "t": round(float(t), 3), "kind": "wrong_direction",
                    "text": state.detail,
                })
        elif event == "double_feed":
            self._emit_alarm(
                "critical", "flow_double_feed",
                f"检测窗出现多件/叠件：{state.detail}；上一件未清前不建新件", t)
            self._flow_events.append({
                "t": round(float(t), 3), "kind": "double_feed",
                "text": state.detail,
            })
        elif event == "arrive_timeout":
            self._emit_alarm(
                "warning", "flow_arrive_timeout",
                f"{state.detail}；仍未开始建件（不会自动放行）", t)
            self._flow_events.append({
                "t": round(float(t), 3), "kind": "arrive_timeout",
                "text": state.detail,
            })
        elif event == "exit_timeout":
            self._emit_alarm(
                "warning", "flow_exit_timeout",
                f"{state.detail}；请确认产品是否卡住/未取走", t)
            self._flow_events.append({
                "t": round(float(t), 3), "kind": "exit_timeout",
                "text": state.detail,
            })
        elif event == "pass_by":
            self.logLine.emit(f"流向门控：{state.detail}")
            self._flow_events.append({
                "t": round(float(t), 3), "kind": "pass_by",
                "text": state.detail,
            })
        elif event == "arrive":
            self._on_flow_arrive(pipe, state, t)
        elif event == "depart":
            self._on_flow_depart(pipe, state, t)
        return

    def _on_flow_arrive(self, pipe: EnginePipeline, state: FlowState,
                        t: float) -> None:
        if self._cycle_active or self._cycle_emitted:
            self._emit_alarm(
                "critical", "flow_double_feed",
                "产品已到位，但上一件尚未收尾；已忽略本次建件", t)
            return
        try:
            pipe.reset_cycle()
        except Exception as exc:
            self.logLine.emit(f"流向到位重置失败：{exc}")
            self._emit_alarm(
                "critical", "flow_reset_failed",
                f"流向到位但检测基线重置失败：{exc}；本件不建立记录", t)
            self._set_evidence(False, pipe)
            return
        self._reset_cycle()
        self._alarmed.clear()
        self._armed = True
        self._reset_pending = False
        self._flow_dir_warned = False
        self._flow_arrive_t = float(t)
        self._flow_depart_t = 0.0
        gate = self._flow_gate
        self._flow_events = list(gate.events) if gate is not None else []
        # 记录真正建立（_ensure_cycle）后再打开证据；视角未就绪时不提前累计
        self._set_evidence(False, pipe)
        self.logLine.emit(
            f"流向到位：面积 {state.area_ratio * 100:.0f}%，"
            f"方向{'OK' if state.direction_ok else '未知/警告'}；建立本件")
        self.alarmEvent.emit({
            "t": round(float(t), 3), "t_rel": 0.0, "level": "info",
            "kind": "flow_arrive", "text": "流向到位，开始本件"})

    def _on_flow_depart(self, pipe: EnginePipeline, state: FlowState,
                        t: float) -> None:
        self._flow_depart_t = float(t)
        gate = self._flow_gate
        if gate is not None:
            self._flow_events = list(gate.events)
        if state.exit_wrong:
            self._emit_alarm(
                "warning", "flow_exit_wrong",
                "产品从非出口侧消失，方向存疑；本件仍按实际工步结果记录", t)
        if self._cycle_active and not self._cycle_emitted:
            self._finish_cycle(aborted=True, reason="flow_exit")
        elif state.arrived and not self._cycle_active:
            self._emit_alarm(
                "critical", "flow_missed_cycle",
                "产品已到位但未能建立检测轮次（视角未就绪/启动失败），"
                "本件未记录；请检查跟踪或相机", t)
        self._close_clip(keep=True)
        try:
            pipe.reset_cycle()
        except Exception as exc:
            self.logLine.emit(f"离开后重置失败：{exc}")
        self._reset_cycle()
        self._alarmed.clear()
        self._armed = False
        self._reset_pending = False
        self._flow_dir_warned = False
        self._set_evidence(False, pipe)
        if gate is not None:
            gate.reset()
        self.logLine.emit("产品已离开检测窗，等待下一件")
        self.alarmEvent.emit({
            "t": round(float(t), 3), "t_rel": 0.0, "level": "info",
            "kind": "flow_depart", "text": "产品已离开，等待下一件"})

    # ------------------------------------------------------ 多视角融合
    def _fuse_view_results(self, pipe: EnginePipeline, view_results: dict,
                           t: float) -> tuple[dict, dict]:
        """把每路 ViewProcessResult 融成全局 FSM 能吃的 signals。"""
        seq = getattr(pipe.pipe, "seq", None)
        if seq is None:
            return {}, {}
        fused: dict = {}
        evidence: dict = {}
        for p in seq.plan:
            assigned = [str(v) for v in (getattr(p, "views", ()) or [])
                        if str(v).strip()] or [pipe.primary_id]
            evs: list[ViewStepEvidence] = []
            for vid in assigned:
                res = view_results.get(vid)
                if res is None:
                    evs.append(ViewStepEvidence(view_id=vid, valid=False,
                                                detail="无信号", t=t))
                    continue
                sig = (res.signals or {}).get(p.id)
                if sig is None:
                    evs.append(ViewStepEvidence(view_id=vid, valid=False,
                                                detail="无本步信号", t=t))
                    continue
                evs.append(ViewStepEvidence(
                    view_id=vid,
                    progress=float(sig.get("progress", 0.0) or 0.0),
                    done=bool(sig.get("done", False)),
                    detail=str(sig.get("detail", "") or ""),
                    items=dict(sig.get("items") or {}),
                    valid=bool(getattr(res, "track_ok", True)),
                    t=float(getattr(res, "t", t) or t)))
            fe = fuse_step(p, evs, assigned)
            fused[p.id] = {"progress": fe.progress, "done": fe.done,
                           "detail": fe.detail, "source": fe.source,
                           "items": fe.items}
            evidence[p.id] = {
                "source": fe.source, "done_views": list(fe.done_views),
                "valid_views": list(fe.valid_views),
                "view_counts": dict(fe.view_counts),
                "items": {k: {"done": bool(v.done), "progress": float(v.progress)}
                          for k, v in (fe.items or {}).items()},
            }
        return fused, evidence

    @staticmethod
    def _active_view_id(pipe: EnginePipeline, state) -> str:
        sid = str(getattr(state, "current", "") or "")
        for p in getattr(pipe.pipe, "plan", []):
            if str(p.id) != sid:
                continue
            vids = [str(v) for v in (getattr(p, "views", ()) or [])
                    if str(v).strip()] or [pipe.primary_id]
            for vid in vids:
                if vid in pipe.views:
                    return vid
        return pipe.primary_id

    def _detected_snapshot(self, pipe: EnginePipeline, view_id: str,
                           view_results: dict, global_state) -> dict:
        res = view_results.get(view_id)
        if res is None:
            res = next(iter(view_results.values()), None)
        if res is None:
            return {"rect": None, "corners": [], "edges": [], "rings": [],
                    "state": global_state, "vac_cov": 0.0, "inliers": 0}
        v = pipe.views.get(res.view_id)
        return {
            "rect": res.rect, "corners": res.corners, "edges": res.edges,
            "rings": res.rings, "state": global_state,
            "vac_cov": float(res.vac_cov),
            "inliers": int(getattr(v.pipe.tracker, "fail_streak", 0))
            if v is not None else 0,
        }

    # ------------------------------------------------------------ 实时取流看门狗
    def _reset_live_rec(self, pipe: EnginePipeline) -> None:
        self._live_rec = {}
        for vid, view in pipe.views.items():
            if view.is_live:
                self._live_rec[vid] = {
                    "fail_since": None, "stage": 0, "stage_t": 0.0,
                    "last_log": 0.0}

    def _live_read_timeout(self, view) -> float | None:
        """海康连续采集按短超时读帧，便于及时发现断流；触发模式不设超时。"""
        if not view.is_live:
            return None
        cap = view.pipe.cap
        if not getattr(cap, "is_hik", False):
            return None
        trig = str((view.pipe.cfg.camera_settings or {}).get("trigger_mode")
                   or "continuous").lower()
        if trig != "continuous":
            return None          # 硬触发/软触发空等是正常的，不能当断流
        return 0.25

    def _note_live_frame(self, pipe: EnginePipeline, vid: str,
                         now: float) -> None:
        view = pipe.views.get(vid)
        if view is not None and view.failed:
            view.failed = ""
        st = self._live_rec.get(vid)
        if st is None or st.get("fail_since") is None:
            return
        dur = max(0.0, now - float(st["fail_since"]))
        self.logLine.emit(f"相机 {vid} 画面已恢复（中断 {dur:.1f}s）")
        st["fail_since"] = None
        st["stage"] = 0
        st["stage_t"] = 0.0
        st["last_log"] = 0.0

    def _handle_live_failure(self, pipe: EnginePipeline, vid: str,
                             now: float) -> None:
        """实时相机没有新帧：等 1s 后重启取流，再 2s 无画面则整机重开。"""
        view = pipe.views.get(vid)
        if view is None or not view.is_live:
            return
        st = self._live_rec.setdefault(
            vid, {"fail_since": None, "stage": 0, "stage_t": 0.0,
                  "last_log": 0.0})
        if st.get("fail_since") is None:
            st["fail_since"] = now
            st["stage"] = 0
            st["stage_t"] = now
            st["last_log"] = 0.0
        elapsed = now - float(st["fail_since"])
        restart_after = max(0.8, float(self._stale_after_s or 1.0))
        reopen_after = 2.0
        cap = view.pipe.cap
        # 阶段 1：先只重启取流（不重开设备），大多数瞬断可直接恢复
        if st["stage"] == 0 and elapsed >= restart_after:
            st["stage"] = 1
            st["stage_t"] = now
            if getattr(cap, "is_hik", False) and hasattr(cap, "restart_stream"):
                try:
                    cap.restart_stream()
                    self.logLine.emit(
                        f"相机 {vid} 取流中断 {elapsed:.1f}s，已重启取流，"
                        "等待画面…")
                except Exception as exc:              # noqa: BLE001
                    # 重启取流本身失败（例如 USB 写错误 0x80000301）时，
                    # 旧句柄多半已不可复用：不要空等 2s 的 reopen_after，
                    # 下一轮直接整机重开，缩短断流/启动空窗。
                    self.logLine.emit(
                        f"相机 {vid} 重启取流失败：{exc}，立即重新打开相机…")
                    st["stage_t"] = now - reopen_after
            else:
                self.logLine.emit(
                    f"相机 {vid} 取流中断 {elapsed:.1f}s，正在重新打开相机…")
                # 非海康源跳过重启，下一次检查直接进入重开阶段
                st["stage_t"] = now - reopen_after
            return
        # 阶段 2：重启取流后仍无画面，整机关闭并按最新配置重新打开；
        # 相机掉线/被占用时打不开很常见，每 2s 重试，提示最多 10s 一条
        if st["stage"] >= 1 and now - float(st["stage_t"]) >= reopen_after:
            st["stage"] = 2
            st["stage_t"] = now
            try:
                msg = pipe.reopen_view(vid)
                self.logLine.emit(
                    f"相机 {vid} 重启取流未恢复，已重新打开（{msg}），"
                    "等待画面…")
            except Exception as exc:                  # noqa: BLE001
                if now - float(st["last_log"]) >= 10.0:
                    st["last_log"] = now
                    self.logLine.emit(
                        f"相机 {vid} 重新打开失败：{exc}；仍在重试…")

    # ------------------------------------------------------------ 主循环
    def _render_needs_copy(self) -> bool:
        """逐件录像要原始帧（view=raw）时渲染必须复制，其余情况可原地叠加。

        2448x2048 整帧复制实测约 7ms，是稳态渲染耗时的主要部分；只有
        raw 录像会在一帧画完后继续消费未叠加的原始帧，才需要保留复制。
        """
        try:
            return bool(self._clip_cfg.enabled
                        and str(self._clip_cfg.view).lower() == "raw")
        except Exception:                             # noqa: BLE001
            return True

    def run(self) -> None:                                  # noqa: C901
        try:
            self._run_loop()
        except BaseException as exc:
            text = f"检测线程异常：{exc}"
            try:
                self.failed.emit(text)
                self.logLine.emit(text)
            except Exception:
                pass
        finally:
            self._finalize_run()

    def _run_loop(self) -> None:
        try:
            pipe = self.build_pipeline()
        except BaseException as exc:                        # SystemExit / OSError
            self.failed.emit(f"启动失败：{exc}")
            for _rec in self._clips.values():
                try:
                    _rec.shutdown()
                except Exception:
                    pass
            self._run_finalized = True
            return
        self.pipe = pipe
        self._run_pipe = pipe
        self._reset_live_rec(pipe)
        self._run_view_pool = None
        self._run_frames = 0
        self._run_t0 = time.perf_counter()
        self._run_finalized = False
        self.ready.emit({"video": pipe.source_desc, "size": pipe.pipe.size,
                         "fps": pipe.pipe.fps, "total": pipe.pipe.total,
                         "ref_index": pipe.pipe.ref_frame_index,
                         "roi": pipe.pipe.roi.info(), "live": pipe.is_live,
                         "camera": getattr(pipe.pipe, "camera_status", {}),
                         "views": pipe.view_infos()})
        self.logLine.emit(f"已连接 {pipe.source_desc} · {pipe.pipe.roi.info()}")
        self._build_flow_gate(pipe)
        if self._mode == "auto_empty" and (
                self._presence is None or not self._presence.ready):
            self.logLine.emit("自动分件缺少空场基准，已退回人工分件")
            self._mode = "manual"
            self._armed = True
            self._reset_pending = True
        if self._mode == "flow" and getattr(pipe.pipe, "seq", None) is None:
            self._emit_alarm(
                "critical", "flow_no_plan",
                "流向分件需要配方工步顺序；当前流水线没有 StepPlan，"
                "已退回人工分件", 0.0)
            self.fallback_manual("配方没有工步顺序")
        if self._mode == "flow" and (
                self._flow_gate is None or not self._flow_gate.ready):
            reason = (self._flow_gate.error if self._flow_gate is not None
                      else "门控未建立")
            self._emit_alarm(
                "critical", "flow_no_ref",
                f"流向分件缺少空场基准（{reason}），已退回人工分件；"
                "请清空检测窗后采集基准并重新开始检测", 0.0)
            self.fallback_manual("流向空场基准不可用")
        if self._mode == "flow":
            self._armed = False
            self._set_evidence(False, pipe)
            self.logLine.emit(
                f"分件模式：流向自动（{self._cycle_cfg.flow.window_label()}）；"
                "等待产品完整进入检测窗")
        elif self._mode != "manual":
            if not self._trigger_start:
                self._armed = False
            self.logLine.emit(
                f"分件模式：{'HTTP 外触发' if self._mode == 'http' else '空场自动'}；"
                "等待触发/工件就位")
        else:
            self._set_evidence(True, pipe)

        self._canvas_frame_no = -1
        self._open_diag(pipe)
        stride = max(1, int(self.recipe.runtime.stride))
        start = pipe.start_index()
        idx = start
        self._reset_cycle()
        if not pipe.is_live:
            pipe.seek(start)          # 只在开始时定位一次，之后顺序读
        view_pool = (ThreadPoolExecutor(
            max_workers=max(1, len(pipe.views)),
            thread_name_prefix="scope-view")
            if len(pipe.views) > 1 else None)
        self._run_view_pool = view_pool
        t_wall = self._run_t0
        while not self._stop:
            if self._pause:
                self.msleep(50)
                continue
            if self._trigger_end:
                self._trigger_end = False
                if self._cycle_active:
                    self._finish_cycle(aborted=True, reason="trigger_end")
                    self._close_clip(keep=True)
                    try:
                        pipe.reset_cycle()
                    except Exception as exc:
                        self.logLine.emit(f"下一件重置失败：{exc}")
                    self._reset_cycle()
                    self._alarmed.clear()
                    self._armed = False
                    self._reset_pending = False
                    if self._mode == "flow":
                        self._set_evidence(False, pipe)
                    self.logLine.emit("收到结束触发，本件已收尾；等待下一次开始触发")
                else:
                    self.logLine.emit("收到结束触发，但当前没有进行中的件")
                continue
            if self._trigger_start:
                self._trigger_start = False
                if self._cycle_active:
                    self.logLine.emit("收到开始触发，但当前件仍在进行中，已忽略")
                else:
                    self._armed = True
                    self.logLine.emit("收到开始触发，等待下一帧建立新件")
            if self._next_cycle:
                self._next_cycle = False
                self._finish_cycle(aborted=True, reason="manual")
                self._close_clip(keep=True)
                try:
                    pipe.reset_cycle()
                except Exception as exc:                 # 重置失败不能静默
                    self.logLine.emit(f"下一件重置失败：{exc}")
                self._reset_cycle()
                self._alarmed.clear()
                self._armed = (self._mode == "manual")
                self._reset_pending = False
                if self._mode == "flow":
                    self._set_evidence(False, pipe)
                self.logLine.emit("已结束本件，下一件重新建立基线")
                self.alarmEvent.emit({
                    "t": 0.0, "t_rel": 0.0, "level": "info",
                    "kind": "next_cycle", "text": "已结束本件，开始下一件"})
                continue
            # 顺序读：逐帧 cap.set(POS_FRAMES) 会每帧重新搜索关键帧，实测拖慢到 1/6
            loop_t0 = time.perf_counter()
            multi_view = len(pipe.views) > 1
            frames: dict = {}
            if multi_view:
                for vid in pipe.views:
                    view = pipe.views[vid]
                    okv, fv = pipe.read(
                        vid, timeout=self._live_read_timeout(view))
                    if okv and fv is not None:
                        frames[vid] = fv
                        self._note_live_frame(pipe, vid, time.monotonic())
                    elif view.is_live:
                        self._handle_live_failure(pipe, vid, time.monotonic())
                        if not view.failed:
                            view.failed = "无信号"
                    elif not view.failed:
                        view.failed = "读取失败"
                        self.logLine.emit(f"视角 {vid} 读取失败，已按失效处理")
                frame = frames.get(pipe.primary_id)
                ok = frame is not None
            else:
                view = pipe.primary
                ok, frame = pipe.read(timeout=self._live_read_timeout(view))
                if ok and frame is not None:
                    self._note_live_frame(pipe, pipe.primary_id,
                                          time.monotonic())
                elif view.is_live:
                    self._handle_live_failure(pipe, pipe.primary_id,
                                              time.monotonic())
            t_frame = (time.perf_counter() - t_wall) if pipe.is_live \
                else idx / max(1.0, pipe.pipe.fps)
            read_ms = (time.perf_counter() - loop_t0) * 1000.0
            cam_seq, cam_age_ms = self._diag_cam_state(pipe)
            if not ok:
                live_still_trying = (
                    (multi_view and pipe.is_live) or pipe.primary.is_live)
                if live_still_trying:
                    # 实时相机断流/取流失败不是“视频结束”：看门狗正在
                    # 重启取流/重开相机，这里跳过本帧继续等下一帧，不结束检测。
                    self.msleep(10)
                    continue
                if self.loop:
                    self.logLine.emit("已到视频末尾，回到参考帧重新开始一轮")
                    self._finish_cycle(aborted=True, reason="loop")
                    self._close_clip(keep=True)
                    try:
                        pipe = self.build_pipeline()
                    except BaseException as exc:
                        self.failed.emit(str(exc))
                        return self._finalize_run()
                    self.pipe = pipe
                    self._run_pipe = pipe
                    self._reset_live_rec(pipe)
                    self._build_flow_gate(pipe)
                    if self._mode == "flow":
                        self._set_evidence(False, pipe)
                    idx, start = pipe.start_index(), pipe.start_index()
                    if not pipe.is_live:
                        pipe.seek(start)
                    self._alarmed.clear()
                    self._reset_cycle()
                    continue
                self._finish_cycle(aborted=True, reason="eof")
                self._close_clip(keep=True)
                break
            if (idx - start) % stride:
                idx += 1
                continue

            self._drain_manual(pipe, t_frame)
            # 门控必须在检测前：到位事件当场重置基线，本帧不累计旧证据
            self._update_flow_gate(
                pipe, frames if multi_view else {pipe.primary_id: frame},
                t_frame)
            if self._reset_pending and not self._cycle_active:
                try:
                    pipe.reset_cycle()
                except Exception as exc:
                    self.logLine.emit(f"建件前重置失败：{exc}")
                self._reset_pending = False
            t0 = time.perf_counter()
            view_results: dict = {}
            if multi_view:
                t_track = time.perf_counter()
                seq = getattr(pipe.pipe, "seq", None)
                active = (seq.active_steps() if seq is not None and
                          self._evidence_enabled else set())
                for vid in frames:
                    pipe.set_active_steps(vid, active)

                def _proc(vid, fv, _active=set(active), _t=float(t_frame)):
                    tr = pipe.track(fv, vid)
                    res = pipe.detect_view(vid, fv, _t, active_steps=_active)
                    tracker = getattr(pipe.views[vid].pipe, "tracker", None)
                    fail_streak = int(getattr(tracker, "fail_streak", 0) or 0)
                    patience = max(1, int(getattr(tracker, "lost_patience", 3)
                                          or 3))
                    res.track_ok = bool(getattr(tr, "ok", True)
                                        or fail_streak < patience)
                    res.inliers = int(getattr(tr, "inliers", 0) or 0)
                    res.points = int(getattr(tr, "point_count", 0) or 0)
                    res.scale = float(getattr(tr, "scale", 1.0) or 1.0)
                    res.angle = float(getattr(tr, "angle_deg", 0.0) or 0.0)
                    return vid, res, tr

                t_detect = time.perf_counter()
                futures = [view_pool.submit(_proc, vid, fv)
                           for vid, fv in frames.items()]
                tracks: dict = {}
                for fut in futures:
                    try:
                        vid, res, tr = fut.result()
                    except Exception as exc:            # 单路异常不能拖垮整轮
                        self.logLine.emit(f"视角处理异常：{exc}")
                        continue
                    view_results[vid] = res
                    tracks[vid] = tr
                t1 = time.perf_counter()
                fused, evidence = self._fuse_view_results(
                    pipe, view_results, t_frame)
                seq = getattr(pipe.pipe, "seq", None)
                if seq is None:
                    state = None
                elif self._evidence_enabled:
                    state = seq.update(t_frame, fused)
                else:
                    state = seq.peek(t_frame)
                self._view_evidence = evidence
                detected = self._detected_snapshot(
                    pipe, pipe.primary_id, view_results, state)
                track_res = tracks.get(pipe.primary_id)
                t2 = time.perf_counter()
                self._timings.append({
                    "track": (t_detect - t_track) * 1000.0,
                    "detect": (t1 - t_detect) * 1000.0,
                    "render": 0.0})
            else:
                track_res = pipe.track(frame)
                t1 = time.perf_counter()
                detected = pipe.detect(frame, t_frame)
                state = detected.get("state")
                t2 = time.perf_counter()
            self._last_t = float(t_frame)
            presence = (self._presence.update(detected.get("rect"))
                        if self._presence is not None else None)
            self._maybe_trigger(pipe, presence, t_frame)
            snap = self._snapshot(
                pipe, detected, track_res, idx, t_frame,
                view_results=view_results if multi_view else None,
                global_state=state if multi_view else None,
                frames=(frames if multi_view else {pipe.primary_id: frame}))
            # 界面还没取走上一次结果时跳过绘制（省 10~25ms/帧），此时沿用上一帧画面，
            # 保证交给界面的快照始终带图，不会出现“状态在动、画面空了”。
            skip_render = self._skip_render_when_busy and self.slot.has_pending()
            render_copy = self._render_needs_copy()
            if multi_view:
                if not skip_render:
                    def _render(vid, fv, _state=state):
                        det_v = self._detected_snapshot(
                            pipe, vid, view_results, _state)
                        return vid, pipe.render(
                            fv, det_v, snap.fps, "",
                            state=_state if vid == pipe.primary_id else None,
                            view_id=vid,
                            draw_panel=(vid == pipe.primary_id),
                            copy=render_copy)

                    futures = [view_pool.submit(_render, vid, fv)
                               for vid, fv in frames.items()]
                    for fut in futures:
                        try:
                            vid, canvas = fut.result()
                        except Exception as exc:        # 渲染异常不该拖垮检测
                            self.logLine.emit(f"视角渲染异常：{exc}")
                            continue
                        if (self._flow_gate is not None
                                and vid == self._flow_gate_view):
                            try:
                                self._flow_gate.draw(canvas)
                            except Exception:
                                pass
                        self._last_view_canvases[vid] = canvas
                        if vid == pipe.primary_id:
                            snap.canvas = canvas
                            self._last_canvas = canvas
                            self._canvas_frame_no = idx
                for vs in snap.views:
                    vs.canvas = self._last_view_canvases.get(vs.id)
                if snap.canvas is None:
                    snap.canvas = self._last_view_canvases.get(pipe.primary_id)
                    if snap.canvas is None:
                        snap.canvas = self._last_canvas
                t3 = time.perf_counter()
                self._timings[-1]["render"] = (t3 - t2) * 1000.0
            elif not skip_render:
                try:
                    snap.canvas = pipe.render(
                        frame, detected, snap.fps, "", copy=render_copy)
                    if self._flow_gate is not None:
                        try:
                            self._flow_gate.draw(snap.canvas)
                        except Exception:
                            pass
                    self._last_canvas = snap.canvas
                    self._canvas_frame_no = idx
                except Exception as exc:                    # 渲染异常不该拖垮检测
                    self.logLine.emit(f"渲染异常：{exc}")
                    snap.canvas = self._last_canvas
            else:
                snap.canvas = self._last_canvas
            if not multi_view:
                if snap.views:
                    snap.views[0].canvas = snap.canvas
            if self._pre_roll is not None and snap.canvas is not None:
                self._pre_roll.push(snap.canvas, t_frame)
            self._write_frame(snap.canvas)
            self._submit_clip(frame, snap, t_frame,
                              view_frames=(frames if multi_view else
                                           {pipe.primary_id: frame}))
            pending_before = self.slot.has_pending()
            # 界面还没取走上一帧时保留它（它带的是新鲜画布）；不要把新状态
            # 配上旧画布塞进槽里，否则界面会显示“状态是新的、图码框是旧的”。
            if not skip_render:
                self.slot.put(snap)
            if not multi_view:
                self._timings.append({"track": (t1 - t0) * 1000.0,
                                      "detect": (t2 - t1) * 1000.0,
                                      "render": (time.perf_counter() - t2) * 1000.0})
            if float(snap.fps or 0) > 0:
                self._fps_est = float(snap.fps)
            self._diag_record(pipe, idx, t_frame, snap, track_res,
                              skip_render, read_ms, loop_t0,
                              cam_seq, cam_age_ms, pending_before)
            self._run_frames += 1
            idx += 1

        self._finalize_run()

    # ------------------------------------------------------------ 诊断录像/日志
    def _diag_cam_state(self, pipe):
        """主视角海康相机的累计取帧序号与当前帧年龄（毫秒）。"""
        try:
            cap = pipe.primary.pipe.cap
        except Exception:                             # noqa: BLE001
            return None, None
        seq = getattr(cap, "_seq", None)
        latest_t = float(getattr(cap, "_latest_t", 0.0) or 0.0)
        age = (time.monotonic() - latest_t) * 1000.0 if latest_t > 0 else None
        return (int(seq) if seq is not None else None), age

    def _open_diag(self, pipe) -> None:
        if not self._diag_enabled:
            return
        try:
            out_root = Path(self._out_dir)
            if not out_root.is_absolute():
                out_root = Path.cwd() / out_root
            diag_dir = out_root / "diag"
            diag_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            token = f"diag-{stamp}"
            video = diag_dir / f"diag_{self.station.id}_{stamp}.mp4"
            log_path = video.with_suffix(".jsonl")
            fh = open(log_path, "w", encoding="utf-8", buffering=1)
            rec = ClipRecorder(self._diag_cfg, on_event=self._on_diag_event)
            rec.open(token, video, 0.0, self._diag_fps, (0, 0))
            self._diag_rec = rec
            self._diag_token = token
            self._diag_fh = fh
            self._diag_video_path = video
            self._diag_log_path = log_path
            self._diag_t0 = None
            self._diag_seq_prev = None
            self._diag_loop_prev = None
            self._diag_events = []
            self._diag_stats = {"frames": 0, "skip_render": 0,
                                "ui_pending": 0, "marker_ran": 0,
                                "marker_ok": 0, "track_lost": 0,
                                "cam_frames": 0, "cam_dropped": 0}
            self.logLine.emit(f"诊断录像开始：{video}")
        except Exception as exc:                      # noqa: BLE001
            self._diag_rec = None
            self._diag_fh = None
            self._diag_video_path = None
            self._diag_log_path = None
            self.logLine.emit(f"诊断录像启动失败：{exc}")

    def _on_diag_event(self, event: dict) -> None:
        """诊断录像写盘线程回调：记录结果，失败时明确提示。"""
        ev = dict(event or {})
        self._diag_events.append(ev)
        status = str(ev.get("status") or "")
        err = str(ev.get("error") or "")
        if status not in ("saved", "closed") or err:
            try:
                self.logLine.emit(
                    f"诊断录像异常（{status or '未知'}）：{err or '未知错误'}")
            except Exception:                         # noqa: BLE001
                pass

    def _close_diag(self) -> None:
        rec, self._diag_rec = self._diag_rec, None
        stats = dict(self._diag_stats or {})
        video = self._diag_video_path
        log_path = self._diag_log_path
        fh, self._diag_fh = self._diag_fh, None
        if fh is not None:
            try:
                fh.flush()
                fh.close()
            except Exception:                         # noqa: BLE001
                pass
        if rec is not None:
            try:
                rec.close(self._diag_token, keep=True)
            except Exception:                         # noqa: BLE001
                pass
            try:
                rec.shutdown()
            except Exception:                         # noqa: BLE001
                pass
            stats["dropped"] = int(getattr(rec, "dropped", 0) or 0)
        events = list(self._diag_events or [])
        if log_path is not None and video is not None:
            summary = {
                "station": str(self.station.id),
                "video": str(video),
                "meta": str(video.with_suffix(".video.json")),
                "log": str(log_path),
                "stats": stats,
                "events": events,
            }
            status = "unknown"
            try:
                vmeta = json.loads(video.with_suffix(".video.json").read_text(
                    encoding="utf-8"))
                summary["video_meta"] = vmeta
                status = str(vmeta.get("status") or "")
            except Exception:                         # noqa: BLE001
                pass
            try:
                log_path.with_suffix(".meta.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2),
                    encoding="utf-8")
            except Exception:                         # noqa: BLE001
                pass
            ok = (status == "saved"
                  and video.exists())
            try:
                if ok:
                    self.logLine.emit(f"诊断录像已保存：{video}")
                else:
                    self.logLine.emit(
                        f"诊断录像保存失败：{video}（{status or '无元数据'}）")
            except Exception:                         # noqa: BLE001
                pass
        self._diag_video_path = None
        self._diag_log_path = None

    def _diag_record(self, pipe, idx, t_frame, snap, track_res,
                     skip_render, read_ms, loop_t0, cam_seq, cam_age_ms,
                     pending_before) -> None:
        fh = self._diag_fh
        if fh is None and self._diag_rec is None:
            return
        if self._diag_t0 is None:
            self._diag_t0 = float(t_frame)
        t_rel = float(t_frame) - float(self._diag_t0)
        loop_ms = None
        if self._diag_loop_prev is not None:
            loop_ms = (loop_t0 - self._diag_loop_prev) * 1000.0
        self._diag_loop_prev = loop_t0
        cam_delta = None
        if cam_seq is not None:
            seq = int(cam_seq)
            if self._diag_seq_prev is not None:
                cam_delta = seq - self._diag_seq_prev
            self._diag_seq_prev = seq
        tm = self._timings[-1] if self._timings else {}
        tracker = getattr(pipe.primary.pipe, "tracker", None)
        marker = dict(getattr(pipe.pipe, "_marker_diag", {}) or {})
        canvas = snap.canvas if snap is not None else None
        canvas_size = ([int(canvas.shape[1]), int(canvas.shape[0])]
                       if canvas is not None else None)
        row = {
            "t_rel": round(t_rel, 3),
            "wall": datetime.now().isoformat(timespec="milliseconds"),
            "idx": int(idx),
            "frame_t": round(float(t_frame), 3),
            "loop_ms": round(loop_ms, 1) if loop_ms is not None else None,
            "read_ms": round(float(read_ms), 1),
            "track_ms": round(float(tm.get("track", 0.0)), 1),
            "detect_ms": round(float(tm.get("detect", 0.0)), 1),
            "render_ms": round(float(tm.get("render", 0.0)), 1),
            "cam_seq": int(cam_seq) if cam_seq is not None else None,
            "cam_delta": cam_delta,
            "cam_age_ms": (round(float(cam_age_ms), 1)
                           if cam_age_ms is not None else None),
            "track_ok_raw": (bool(getattr(track_res, "ok", True))
                             if track_res is not None else None),
            "track_ok": bool(getattr(snap, "track_ok", True)),
            "inliers": int(getattr(snap, "inliers", 0) or 0),
            "fail_streak": int(getattr(tracker, "fail_streak", 0) or 0),
            "lost_patience": int(getattr(tracker, "lost_patience", 3) or 3),
            "reanchored": (bool(getattr(track_res, "reanchored", False))
                           if track_res is not None else False),
            "skip_render": bool(skip_render),
            "canvas_from": int(self._canvas_frame_no),
            "ui_pending": bool(pending_before),
            "marker": marker,
            "fps_calc": round(float(getattr(snap, "fps", 0.0) or 0.0), 2),
            "canvas_size": canvas_size,
        }
        rec = self._diag_rec
        if rec is not None and canvas is not None:
            rec.submit(self._diag_token, canvas, t_rel)
            row["vid_submit"] = True
        elif rec is not None:
            row["vid_submit"] = False
        if fh is not None:
            try:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            except Exception:                         # noqa: BLE001
                pass
        st = self._diag_stats
        st["frames"] = int(st.get("frames", 0)) + 1
        if skip_render:
            st["skip_render"] = int(st.get("skip_render", 0)) + 1
        if pending_before:
            st["ui_pending"] = int(st.get("ui_pending", 0)) + 1
        if marker.get("ran"):
            st["marker_ran"] = int(st.get("marker_ran", 0)) + 1
            if marker.get("ok"):
                st["marker_ok"] = int(st.get("marker_ok", 0)) + 1
        if not row["track_ok"]:
            st["track_lost"] = int(st.get("track_lost", 0)) + 1
        if cam_delta is not None:
            st["cam_frames"] = int(st.get("cam_frames", 0)) + max(0, cam_delta)
            st["cam_dropped"] = (int(st.get("cam_dropped", 0))
                                 + max(0, cam_delta - 1))

    def _finalize_run(self) -> None:
        """停止/异常都走这里：收尾本轮、关录像、释放相机、发 finishedCycle。"""
        if getattr(self, "_run_finalized", False):
            return
        self._run_finalized = True
        self._finish_cycle(aborted=True, reason="stop")
        self._close_clip(keep=True)
        self._close_diag()
        pool = getattr(self, "_run_view_pool", None)
        if pool is not None:
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
        pipe = getattr(self, "pipe", None) or getattr(self, "_run_pipe", None)
        if pipe is not None:
            for _vid, _view in pipe.views.items():
                try:
                    _view.pipe.cap.release()
                except Exception:
                    pass
        self._close_writer()
        for _rec in self._clips.values():
            try:
                _rec.shutdown()
            except Exception:
                pass
        writer = getattr(self, "_thumb_writer", None)
        if writer is not None:
            try:
                writer.shutdown()
            except Exception:
                pass
        t0 = float(getattr(self, "_run_t0", 0.0) or time.perf_counter())
        frames = int(getattr(self, "_run_frames", 0))
        elapsed = max(0.0, time.perf_counter() - t0)
        self.finishedCycle.emit({"frames": frames, "elapsed": elapsed,
                                 "fps": frames / max(1e-6, elapsed),
                                 "stopped": self._stop})

    # ------------------------------------------------------------ 视频录制
    def _write_frame(self, canvas) -> None:
        if not self._record_enabled or canvas is None or getattr(canvas, "size", 0) == 0:
            return
        try:
            if self._writer is None:
                out_dir = Path(self._out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                self._record_path = str(
                    out_dir / f"{self.station.id}_{datetime.now():%Y%m%d_%H%M%S}.mp4")
                self._writer = cv2.VideoWriter(
                    self._record_path, cv2.VideoWriter_fourcc(*"mp4v"),
                    max(1.0, float(self.pipe.pipe.fps)), self._frame_size(canvas))
                if not self._writer.isOpened():
                    self._writer = None
                    self._record_enabled = False
                    self.logLine.emit("录像失败：无法创建 mp4（编码器或路径不可用）")
                    return
                self.logLine.emit(f"开始录像：{self._record_path}")
            frame = canvas
            if self._out_scale and abs(self._out_scale - 1.0) > 1e-6:
                frame = cv2.resize(frame, None, fx=self._out_scale,
                                   fy=self._out_scale, interpolation=cv2.INTER_AREA)
            if self._writer_size and (frame.shape[1], frame.shape[0]) != self._writer_size:
                frame = cv2.resize(frame, self._writer_size,
                                   interpolation=cv2.INTER_AREA)
            self._writer.write(frame)
        except Exception as exc:                    # 录像失败不能拖垮检测
            self._record_enabled = False
            self.logLine.emit(f"录像异常，已停止录像：{exc}")
            self._close_writer()

    def _frame_size(self, canvas) -> tuple[int, int]:
        h, w = canvas.shape[:2]
        if self._out_scale and abs(self._out_scale - 1.0) > 1e-6:
            w = max(2, int(round(w * self._out_scale)))
            h = max(2, int(round(h * self._out_scale)))
        self._writer_size = (w, h)
        return self._writer_size

    def _close_writer(self) -> None:
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None
            if self._record_path:
                self.logLine.emit(f"录像已保存：{self._record_path}")
            self._record_path = ""

    # ------------------------------------------------------------ 快照组装
    def _snapshot(self, pipe: EnginePipeline, detected: dict, track_res,
                  idx: int, t: float, view_results: dict | None = None,
                  global_state=None, frames: dict | None = None) -> LiveSnapshot:
        state = global_state if global_state is not None else detected["state"]
        rows = getattr(state, "rows", None)
        if rows is not None:
            steps, cur_key = self._sequence_views(state)
        else:
            steps, cur_key = self._legacy_views(state)
        self._last_state = state
        self._last_steps = steps
        self._ensure_cycle(state, steps, pipe, view_results)
        self._capture_thumbs(pipe, steps, frames, float(state.time))
        if self._cycle_active and view_results and not self._cycle_emitted:
            lost = self._required_lost(pipe, view_results)
            if lost:
                if self._view_lost_since is None:
                    self._view_lost_since = float(state.time)
                    self._emit_alarm(
                        "critical", "view_lost",
                        f"必需视角失效：{'、'.join(lost)}；"
                        f"{self._view_lost_abort_s:.0f}s 后本件按未完成收尾",
                        state.time)
                elif (state.time - self._view_lost_since
                      >= self._view_lost_abort_s):
                    self._finish_cycle(aborted=True, reason="view_lost")
            else:
                self._view_lost_since = None

        # 工步超时报警（每个工步只报一次，直到重新开始一轮）
        for view in steps:
            if view.status == "ing" and view.late:
                if ("late", view.id) not in self._alarmed:
                    self._alarmed.add(("late", view.id))
                    self._emit_alarm("warning", "step_over",
                                     f"{view.name} 超时，已按允许延后完成放行；"
                                     f"仍可补做，后续工步继续", state.time,
                                     key=f"step_over:{view.id}")
                continue
            if (view.status == "ing" and not view.forced and view.timeout_s > 0
                    and view.elapsed > view.timeout_s
                    and ("over", view.id) not in self._alarmed):
                self._alarmed.add(("over", view.id))
                self._emit_alarm("warning", "step_over",
                                 f"{view.name} 已用时 {view.elapsed:.0f}s，"
                                 f"超过设定 {view.timeout_s:.0f}s", state.time,
                                 key=f"step_over:{view.id}")
            if view.tolerated and ("ng", view.id) not in self._alarmed:
                self._alarmed.add(("ng", view.id))
                self._emit_alarm("warning", "tolerance_ng",
                                 f"{view.name} 延后完成期限已到仍未完成，已记 NG；"
                                 f"整轮检测继续", state.time,
                                 key=f"tolerance_ng:{view.id}")
        limit = float(getattr(self.station.policy, "cycle_timeout_s", 0.0) or 0.0)
        if (limit > 0 and state.cycle_time > limit
                and not self._cycle_over_alarmed):
            self._cycle_over_alarmed = True
            self._emit_alarm("warning", "cycle_over",
                             f"本轮已用时 {state.cycle_time:.0f}s，"
                             f"超过节拍上限 {limit:.0f}s", state.time)

        timings = {k: (float(np.mean([x[k] for x in self._timings])) if self._timings else 0.0)
                   for k in ("track", "detect", "render")}
        total_ms = sum(timings.values())
        timings["fps"] = 1000.0 / total_ms if total_ms > 1e-6 else 0.0

        active_vid = self._active_view_id(pipe, state) if view_results else pipe.primary_id
        active_pipe = (pipe.views[active_vid].pipe
                       if active_vid in pipe.views else pipe.pipe)
        active_result = (view_results or {}).get(active_vid)
        snap = LiveSnapshot(
            t=state.time, frame_no=idx, fps=timings["fps"], steps=steps,
            current_key=cur_key, finished=bool(state.finished),
            cycle_time=float(state.cycle_time), cycle_t0=float(self._cycle_t0),
            marked=active_pipe.weld.marked_count,
            rings=len(active_pipe.weld.states),
            vacuum_cov=(float(active_result.vac_cov)
                        if active_result is not None else float(detected["vac_cov"])),
            fg_ratio=float(active_pipe.vacuum.last_fg_ratio),
            heat_active=bool(active_pipe._vac_active), timings=timings,
            marker_state=(active_pipe._marker_loc.state
                          if getattr(active_pipe, "_marker_loc", None) is not None
                          else ""),
            marker_rms=float(getattr(active_pipe._marker_loc, "rms_px", 0.0)
                             if getattr(active_pipe, "_marker_loc", None) is not None
                             else 0.0),
            marker_ids=tuple(getattr(active_pipe._marker_loc, "ids", ())
                             if getattr(active_pipe, "_marker_loc", None) is not None
                             else ()),
            marker_tip=(tuple(active_pipe._marker_tip_rect)
                        if getattr(active_pipe, "_marker_tip_rect", None) is not None
                        else None),
            marker_stable=bool(getattr(active_pipe._marker_loc, "stable", False)
                               if getattr(active_pipe, "_marker_loc", None) is not None
                               else False),
            marker_corner_window=bool(getattr(
                active_pipe._marker_loc, "corner_window", False)
                if getattr(active_pipe, "_marker_loc", None) is not None
                else False),
            marker_samples=int(getattr(active_pipe._marker_loc, "samples", 0)
                               if getattr(active_pipe, "_marker_loc", None) is not None
                               else 0),
            marker_t_std=float(getattr(
                active_pipe._marker_loc, "t_std_mm", 0.0)
                if getattr(active_pipe, "_marker_loc", None) is not None else 0.0),
            marker_r_std=float(getattr(
                active_pipe._marker_loc, "r_std_deg", 0.0)
                if getattr(active_pipe, "_marker_loc", None) is not None else 0.0),
            marker_dwell_s=float(getattr(
                active_pipe._marker_loc, "tip_dwell_s", 0.0)
                if getattr(active_pipe, "_marker_loc", None) is not None else 0.0),
            marker_tip_stable=bool(getattr(
                active_pipe._marker_loc, "tip_stable", False)
                if getattr(active_pipe, "_marker_loc", None) is not None
                else False),
            marker_tip_dev=float(getattr(
                active_pipe._marker_loc, "tip_dev_mm", 0.0)
                if getattr(active_pipe, "_marker_loc", None) is not None else 0.0),
            recording=bool(self._record_id and not self._clip_closed),
            clip_name=(Path(self._clip_rel).name if self._clip_rel else ""),
            trigger_mode=str(self._mode), armed=bool(self._armed))
        gate_state = self._flow_state
        if gate_state is not None:
            snap.gate_state = str(gate_state.state)
            snap.gate_detail = str(gate_state.detail or "")
            snap.gate_ready = bool(gate_state.ready)
            snap.gate_present = bool(gate_state.present)
            snap.gate_arrived = bool(gate_state.arrived)
            snap.gate_dir_ok = bool(gate_state.direction_ok)
            snap.gate_area = float(gate_state.area_ratio)
            snap.gate_window = tuple(gate_state.window)
            snap.gate_window_norm = tuple(gate_state.window_norm)
            snap.gate_crop = gate_state.crop
        elif self._flow_gate is not None:
            snap.gate_state = "no_ref" if not self._flow_gate.ready else "empty"
            snap.gate_detail = self._flow_gate.error
            snap.gate_ready = bool(self._flow_gate.ready)
            snap.gate_window = tuple(self._flow_gate.window)
        if track_res is not None:
            # 单帧 LK 失败时 tracker 仍沿用上一帧变换矩阵，不算真正丢失；
            # 连续失败达到 lost_patience 才按丢失处理，避免报警刷屏。
            tracker = getattr(getattr(getattr(pipe, "primary", None), "pipe", None),
                              "tracker", None)
            fail_streak = int(getattr(tracker, "fail_streak", 0) or 0)
            patience = max(1, int(getattr(tracker, "lost_patience", 3) or 3))
            snap.track_ok = bool(getattr(track_res, "ok", True)
                                 or fail_streak < patience)
            snap.inliers = int(getattr(track_res, "inliers", 0))
            snap.points = int(getattr(track_res, "point_count", 0))
            snap.track_scale = float(getattr(track_res, "scale", 1.0))
            snap.track_angle = float(getattr(track_res, "angle_deg", 0.0))
            # 起始头几帧还没有前一帧可比，跟踪必然“未锁定”，不算异常。
            # 流向模式在到位前本来就没有工件可跟，也不报“跟踪丢失”。
            warmed = (idx - pipe.start_index()) > 3
            if self._mode == "flow" and not self._cycle_active:
                self._alarmed.discard("track")
            elif warmed and not snap.track_ok and "track" not in self._alarmed:
                self._alarmed.add("track")
                self._emit_alarm("critical", "track_lost",
                                 "工件跟踪丢失，正在尝试重新定位", state.time)
            elif snap.track_ok:
                self._alarmed.discard("track")
        snap.rect = detected.get("rect")
        if view_results:
            for vid, v in pipe.views.items():
                res = view_results.get(vid)
                if res is None:
                    snap.views.append(ViewSnapshot(
                        id=vid, name=v.name, canvas=None, rect=None,
                        track_ok=False, stale=True, failed=v.failed or "无信号"))
                    continue
                vp = v.pipe
                snap.views.append(ViewSnapshot(
                    id=vid, name=v.name,
                    canvas=None, rect=res.rect,
                    fps=float(getattr(res, "fps", 0.0) or 0.0),
                    track_ok=bool(getattr(res, "track_ok", True)),
                    inliers=int(getattr(res, "inliers", 0) or 0),
                    points=int(getattr(res, "points", 0) or 0),
                    track_scale=float(getattr(res, "scale", 1.0) or 1.0),
                    track_angle=float(getattr(res, "angle", 0.0) or 0.0),
                    failed=str(getattr(v, "failed", "") or ""),
                    marked=int(vp.weld.marked_count) if vp is not None else 0,
                    rings=len(vp.weld.states) if vp is not None else 0,
                    vacuum_cov=float(getattr(res, "vac_cov", 0.0) or 0.0),
                    fg_ratio=(float(vp.vacuum.last_fg_ratio)
                              if vp is not None else 0.0),
                    marker_state=(vp._marker_loc.state
                                  if vp is not None and
                                  getattr(vp, "_marker_loc", None) is not None
                                  else ""),
                    marker_rms=float(getattr(vp._marker_loc, "rms_px", 0.0)
                                     if vp is not None and
                                     getattr(vp, "_marker_loc", None) is not None
                                     else 0.0),
                    marker_ids=tuple(getattr(vp._marker_loc, "ids", ())
                                     if vp is not None and
                                     getattr(vp, "_marker_loc", None) is not None
                                     else ()),
                    marker_tip=(tuple(vp._marker_tip_rect)
                                if vp is not None and
                                getattr(vp, "_marker_tip_rect", None) is not None
                                else None),
                    marker_stable=bool(getattr(vp._marker_loc, "stable", False)
                                       if vp is not None and
                                       getattr(vp, "_marker_loc", None) is not None
                                       else False),
                    marker_corner_window=bool(getattr(
                        vp._marker_loc, "corner_window", False)
                        if vp is not None and
                        getattr(vp, "_marker_loc", None) is not None else False),
                    marker_samples=int(getattr(vp._marker_loc, "samples", 0)
                                       if vp is not None and
                                       getattr(vp, "_marker_loc", None) is not None
                                       else 0),
                    marker_t_std=float(getattr(vp._marker_loc, "t_std_mm", 0.0)
                                       if vp is not None and
                                       getattr(vp, "_marker_loc", None) is not None
                                       else 0.0),
                    marker_r_std=float(getattr(vp._marker_loc, "r_std_deg", 0.0)
                                       if vp is not None and
                                       getattr(vp, "_marker_loc", None) is not None
                                       else 0.0),
                    marker_dwell_s=float(getattr(
                        vp._marker_loc, "tip_dwell_s", 0.0)
                        if vp is not None and
                        getattr(vp, "_marker_loc", None) is not None else 0.0),
                    marker_tip_stable=bool(getattr(
                        vp._marker_loc, "tip_stable", False)
                        if vp is not None and
                        getattr(vp, "_marker_loc", None) is not None
                        else False),
                    marker_tip_dev=float(getattr(
                        vp._marker_loc, "tip_dev_mm", 0.0)
                        if vp is not None and
                        getattr(vp, "_marker_loc", None) is not None else 0.0),
                    timings=dict(timings)))
        else:
            snap.views.append(ViewSnapshot(
                id=pipe.primary_id, name=pipe.primary.name, canvas=None,
                rect=snap.rect, fps=snap.fps, track_ok=snap.track_ok,
                inliers=snap.inliers, points=snap.points,
                track_scale=snap.track_scale, track_angle=snap.track_angle,
                marked=snap.marked, rings=snap.rings,
                vacuum_cov=snap.vacuum_cov, fg_ratio=snap.fg_ratio,
                marker_state=snap.marker_state, marker_rms=snap.marker_rms,
                marker_ids=tuple(snap.marker_ids),
                marker_tip=snap.marker_tip,
                marker_stable=snap.marker_stable,
                marker_corner_window=snap.marker_corner_window,
                marker_samples=snap.marker_samples,
                marker_t_std=snap.marker_t_std,
                marker_r_std=snap.marker_r_std,
                marker_dwell_s=snap.marker_dwell_s,
                marker_tip_stable=snap.marker_tip_stable,
                marker_tip_dev=snap.marker_tip_dev,
                timings=dict(timings)))
        self._sample_cycle(state, steps, snap, track_res)
        self._maybe_finish_cycle(state)
        return snap

    def _capture_thumbs(self, pipe: EnginePipeline, steps: list[StepView],
                        frames: dict | None, t: float) -> None:
        """工步首次 ok/ng/manual 时留一张确认帧；异步写盘，不参与判定。"""
        if (not self._thumb_enabled or self._thumb_writer is None
                or not self._record_id or self._clip_root is None
                or not frames):
            return
        for view in steps:
            if view.id in self._thumbs_taken:
                continue
            if len(self._step_thumbs) >= self._thumb_max:
                break
            if view.status == "ok":
                kind = "ok"
            elif view.status == "ng":
                kind = "ng"
            elif bool(view.manual):
                kind = "manual"
            else:
                continue
            assigned = [str(v) for v in (view.assigned_views or [])
                        if str(v) in pipe.views]
            vid = next((v for v in assigned if frames.get(v) is not None),
                       pipe.primary_id)
            frame = frames.get(vid)
            if frame is None:
                vid = next(iter(frames), pipe.primary_id)
                frame = frames.get(vid)
            if frame is None:
                continue
            step_def = self._step_defs.get(view.id)
            refs = list(getattr(step_def, "roi_refs", ()) or ())
            quads = []
            cv = self.calib.view(vid)
            if cv is not None:
                for ref in refs:
                    group = cv.group(str(ref))
                    if group is None:
                        continue
                    for roi in getattr(group, "rois", ()) or ():
                        quad = getattr(roi, "quad", None)
                        if quad is not None:
                            quads.append(quad)
            target = pipe.views.get(vid) or pipe.views.get(pipe.primary_id)
            engine = getattr(target, "pipe", None) if target is not None else None
            matrix = (engine.tracker.ref_to_frame_matrix()
                      if engine is not None else np.eye(3))
            warped = transform_quads(quads, matrix)
            if kind == "ng" and self._thumb_ng_full:
                crop, mode = frame, "full"
            else:
                crop, mode = crop_for_quads(frame, warped, margin=0.2)
            px = self._thumb_step_px if mode == "roi" else max(self._thumb_step_px, 320)
            day = self._record_id[:8] if len(self._record_id) >= 8 \
                else datetime.now().strftime("%Y%m%d")
            rel = f"{day}/{self._record_id}.thumbs/{view.id}.jpg"
            if not self._thumb_writer.submit(self._clip_root / rel, crop,
                                             px, self._thumb_quality):
                continue
            self._step_thumbs[view.id] = {
                "thumb": rel, "thumb_t": round(float(t), 3),
                "thumb_kind": kind, "thumb_fallback": mode,
            }
            self._thumbs_taken.add(view.id)

    # ------------------------------------------------------ 本轮记录（旁路）
    def _reset_cycle(self) -> None:
        self._cycle_active = False
        self._cycle_emitted = False
        self._cycle_t0 = 0.0
        self._cycle_anchor = 0.0
        self._cycle_start_wall = ""
        self._cycle_operator = ""
        self._cycle_operator_id = ""
        self._cycle_shift = ""
        self._cycle_shift_id = ""
        self._cycle_signals = []
        self._cycle_alarms = []
        self._last_sample_t = -1e9
        self._cycle_over_alarmed = False
        self._last_state = None
        self._last_steps = []
        self._thumbs_taken = set()
        self._step_thumbs = {}
        self._alarm_throttle.reset()
        self._alarm_entries = {}
        self._view_evidence = {}
        self._last_view_canvases = {}
        self._start_wait_since = None
        self._start_wait_alarmed = False
        self._view_lost_since = None
        self._flow_arrive_t = 0.0
        self._flow_depart_t = 0.0
        self._flow_events = []
        self._flow_dir_warned = False
        # 逐件录像的本轮状态；写盘线程本身常驻，不在这里退出
        self._record_id = ""
        self._clip_rel = ""
        self._clip_path = None
        self._clip_t0 = 0.0
        self._clip_finish_t = None
        self._clip_closed = True
        self._clip_keep = True
        self._clip_states = {}

    def _views_ready(self, pipe: EnginePipeline | None,
                     view_results: dict | None) -> bool:
        """开件前的视角健康检查：必需视角必须有结果且跟踪正常。"""
        if pipe is None or not view_results:
            return True
        for vid, view in pipe.views.items():
            if not bool(getattr(view, "blocking_required", False)):
                continue
            res = view_results.get(vid)
            if res is None or not bool(getattr(res, "track_ok", True)):
                return False
        return True

    def _required_lost(self, pipe: EnginePipeline | None,
                       view_results: dict | None) -> list[str]:
        if pipe is None or not view_results:
            return []
        lost: list[str] = []
        for vid, view in pipe.views.items():
            if not bool(getattr(view, "blocking_required", False)):
                continue
            res = view_results.get(vid)
            if res is None or not bool(getattr(res, "track_ok", True)):
                lost.append(str(vid))
        return lost

    def _ensure_cycle(self, state, steps: list[StepView],
                      pipe: EnginePipeline | None = None,
                      view_results: dict | None = None) -> None:
        if self._cycle_active:
            starts = [float(v.started_at) for v in steps
                      if v.enabled and v.started_at >= 0
                      and float(v.started_at) >= self._cycle_anchor - 1e-6]
            if starts:
                self._cycle_t0 = min(starts)
            return
        if not self._armed:
            return
        if not self._views_ready(pipe, view_results):
            if self._start_wait_since is None:
                self._start_wait_since = float(state.time)
            if (not self._start_wait_alarmed
                    and state.time - self._start_wait_since
                    >= self._start_wait_alarm_s):
                self._start_wait_alarmed = True
                self._emit_alarm(
                    "warning", "view_start_wait",
                    "必需视角尚未就绪（无画面/跟踪丢失），暂不开始本件",
                    state.time)
            return
        self._start_wait_since = None
        self._start_wait_alarmed = False
        self._cycle_active = True
        self._cycle_start_wall = datetime.now().astimezone().isoformat(
            timespec="seconds")
        self._cycle_anchor = float(state.time)
        self._cycle_t0 = float(state.time)
        self._cycle_index += 1
        self._begin_cycle_record(float(state.time))
        if self._mode == "flow":
            # 记录真正建立后才允许累计证据；上一帧的门控/预热从零开始
            self._set_evidence(True, pipe)
        starts = [float(v.started_at) for v in steps
                  if v.enabled and v.started_at >= 0
                  and float(v.started_at) >= self._cycle_anchor - 1e-6]
        if starts:
            self._cycle_t0 = min(starts)

    # ------------------------------------------------------ 逐件录像（旁路）
    def _clip_fps(self) -> float:
        """文件源按“源帧率/stride”写，实时源按实测处理帧率写。

        实时相机标称 30fps、实际只处理 ~15fps 时，若按标称写会变成 2 倍速；
        这里优先用滚动测速，文件源则用源帧率（保证内容实时）。
        """
        try:
            pipe = self.pipe.pipe
            if not self.pipe.is_live:
                return max(1.0, float(pipe.fps or 0)
                           / max(1, int(self.recipe.runtime.stride)))
        except Exception:
            pass
        return max(5.0, min(60.0, float(self._fps_est or self._clip_cfg.fps)))

    def _records_bytes(self) -> int:
        now = time.time()
        if now - self._bytes_cache_t < 60.0:
            return self._bytes_cache
        total = 0
        try:
            for dirpath, _dirs, files in os.walk(str(self._clip_root)):
                for name in files:
                    if name.endswith((".mp4", ".json", ".csv")):
                        try:
                            total += os.path.getsize(os.path.join(dirpath, name))
                        except OSError:
                            pass
        except OSError:
            total = 0
        self._bytes_cache_t = now
        self._bytes_cache = total
        return total

    def _clip_can_record(self, t: float) -> bool:
        """磁盘水位/总量配额门控；失败只跳过录像，不影响检测。"""
        if self._clip_root is None:
            return False
        try:
            self._clip_root.mkdir(parents=True, exist_ok=True)
            free_gb = shutil.disk_usage(str(self._clip_root)).free / 1e9
        except OSError:
            free_gb = 0.0
        need = float(self._clip_cfg.min_free_gb or 0.0)
        if need > 0 and free_gb < need:
            if self._disk_alarm != "disk_low":
                self._emit_alarm(
                    "critical", "disk_low",
                    f"录像目录剩余 {free_gb:.1f} GB，低于 {need:.1f} GB，"
                    "已跳过本件录像；请清理磁盘或调整阈值", t)
            self._disk_alarm = "disk_low"
            return False
        if self._max_total_gb > 0:
            total_gb = self._records_bytes() / 1e9
            if total_gb >= self._max_total_gb:
                if self._disk_alarm != "storage_quota":
                    self._emit_alarm(
                        "warning", "storage_quota",
                        f"记录目录已占用 {total_gb:.1f} GB，达到上限 "
                        f"{self._max_total_gb:.1f} GB，已跳过本件录像", t)
                self._disk_alarm = "storage_quota"
                return False
        if self._disk_alarm:
            self._disk_alarm = ""
            self.logLine.emit("录像磁盘水位/配额已恢复，下一件恢复录像")
        return True

    def _disk_runtime_guard(self, t: float) -> None:
        if self._clip_root is None or t - self._last_disk_check < 5.0:
            return
        self._last_disk_check = float(t)
        need = float(self._clip_cfg.min_free_gb or 0.0)
        if need <= 0:
            return
        try:
            free_gb = shutil.disk_usage(str(self._clip_root)).free / 1e9
        except OSError:
            return
        if free_gb < need:
            self._emit_alarm(
                "critical", "disk_low",
                f"录像目录剩余 {free_gb:.1f} GB，低于 {need:.1f} GB，"
                "本件录像已提前收尾", t)
            self._close_clip(keep=True)

    def _advance_cycle(self, pipe, t: float) -> None:
        """本件收尾并进入等待下一件状态（自动分件/HTTP 模式）。"""
        self._close_clip(keep=True)
        try:
            pipe.reset_cycle()
        except Exception as exc:
            self.logLine.emit(f"下一件重置失败：{exc}")
        self._reset_cycle()
        self._alarmed.clear()
        self._armed = False
        self._reset_pending = False
        self.logLine.emit("本件已收尾，等待下一件触发")
        self.alarmEvent.emit({
            "t": round(float(t), 3), "t_rel": 0.0, "level": "info",
            "kind": "cycle_wait", "text": "本件已收尾，等待下一件"})

    def _maybe_trigger(self, pipe, presence, t: float) -> None:
        if self._mode == "flow":
            return                  # 流向门控在检测前处理，不走旧的 presence 路径
        if self._mode == "auto_empty" and self._presence is not None:
            if (not self._cycle_active and not self._armed
                    and self._presence.stable_present):
                self._armed = True
                self._reset_pending = True
                self.logLine.emit(
                    f"检测到工件就位（差异 {self._presence.last_diff:.1f}），开始本件")
            if (self._cycle_active and self._cycle_emitted
                    and self._cycle_cfg.auto_next
                    and self._presence.stable_absent):
                finish_t = self._clip_finish_t if self._clip_finish_t is not None else t
                if t - finish_t >= self._clip_cfg.post_roll_s + 0.5:
                    self._advance_cycle(pipe, t)
                    return
        if (self._mode == "http" and self._cycle_active
                and self._cycle_emitted and self._cycle_cfg.auto_next):
            finish_t = self._clip_finish_t if self._clip_finish_t is not None else t
            if t - finish_t >= self._clip_cfg.post_roll_s + 0.5:
                self._advance_cycle(pipe, t)

    def _recorder_for(self, view_id: str):
        rec = self._clips.get(view_id)
        if rec is None and self._clip_cfg.enabled and self._clip_root is not None:
            rec = ClipRecorder(
                self._clip_cfg,
                on_event=lambda ev, cid=view_id: self._on_clip_event_view(cid, ev))
            self._clips[view_id] = rec
            if view_id == getattr(self.pipe, "primary_id", ""):
                self._clip = rec
        return rec

    def _begin_cycle_record(self, t0: float) -> None:
        stamp = datetime.now()
        self._cycle_operator = self._records_operator
        self._cycle_operator_id = self._records_operator_id
        self._cycle_shift = self._records_shift
        self._cycle_shift_id = self._records_shift_id
        self._record_id = (f"{stamp:%Y%m%d-%H%M%S}-{self.station.id}-"
                           f"{uuid.uuid4().hex[:4]}")
        self._clip_rel = ""
        self._clip_path = None
        self._clip_t0 = float(t0)
        self._clip_finish_t = None
        self._clip_closed = True
        self._clip_keep = True
        self._clip_states = {}
        if not self._clip_cfg.enabled or self._clip_root is None:
            return
        policy = self._clip_cfg.policy
        if policy == "sample":
            every = max(1, int(self._clip_cfg.sample_every))
            if (self._cycle_index - 1) % every != 0:
                return
        if not self._clip_can_record(float(t0)):
            return
        day = stamp.strftime("%Y%m%d")
        pre = self._pre_roll.snapshot() if self._pre_roll is not None else []
        if pre:
            self._clip_t0 = float(pre[0][0])
        fps = self._clip_fps()
        primary_id = str(getattr(self.pipe, "primary_id", "CAM1"))
        views = getattr(self.pipe, "views", {}) or {}
        for vid, view in views.items():
            rel = (f"{day}/{self._record_id}.mp4" if vid == primary_id
                   else f"{day}/{self._record_id}.{vid}.mp4")
            path = self._clip_root / rel
            size = (0, 0)
            try:
                size = tuple(int(v) for v in getattr(view.pipe, "size", (0, 0)))
            except Exception:
                pass
            rec = self._recorder_for(vid)
            if rec is None:
                continue
            rec.open(self._record_id, path, self._clip_t0, fps, size)
            self._clip_states[vid] = {
                "file": rel, "path": path, "closed": False,
                "name": str(getattr(view, "name", vid)),
                "t0": float(self._clip_t0), "status": "recording",
            }
            if vid == primary_id:
                self._clip = rec
                self._clip_rel = rel
                self._clip_path = path
                for pre_t, pre_frame in pre:
                    rec.submit(self._record_id, pre_frame, pre_t)
        self._clip_closed = not bool(self._clip_states)

    def _submit_clip(self, frame, snap, t: float,
                     view_frames: dict | None = None) -> None:
        if not self._clip_states or not self._record_id or self._clip_closed:
            return
        if (self._clip_finish_t is not None
                and t - self._clip_finish_t >= self._clip_cfg.post_roll_s):
            self._close_clip(keep=True)
            return
        if self._clip_cfg.view == "raw":
            images = dict(view_frames or {})
            if not images:
                images = {str(getattr(self.pipe, "primary_id", "")): frame}
        else:
            images = {str(vs.id): vs.canvas
                      for vs in (getattr(snap, "views", None) or [])}
        for vid, state in self._clip_states.items():
            if state.get("closed"):
                continue
            image = images.get(vid)
            if image is None or getattr(image, "size", 0) == 0:
                continue
            rec = self._clips.get(vid)
            if rec is not None:
                rec.submit(self._record_id, image, t)
        self._disk_runtime_guard(t)
        if t - self._clip_t0 > self._clip_cfg.max_clip_s:
            self._close_clip(keep=True)

    def _close_clip(self, keep: bool = True) -> None:
        if not self._record_id or self._clip_closed:
            return
        self._clip_closed = True
        self._clip_keep = bool(keep)
        for vid, state in self._clip_states.items():
            if state.get("closed"):
                continue
            state["closed"] = True
            if not keep:
                state["file"] = ""
                state["status"] = "discarded"
            rec = self._clips.get(vid)
            if rec is None:
                continue
            try:
                rec.close(self._record_id, keep=keep)
            except Exception as exc:
                self.logLine.emit(f"视角 {vid} 录像收尾失败：{exc}")
        if not keep:
            self._clip_rel = ""

    def _on_clip_event_view(self, camera_id: str, event: dict) -> None:
        ev = dict(event or {})
        ev["camera_id"] = str(camera_id)
        state = self._clip_states.get(str(camera_id))
        if state is not None:
            status = str(ev.get("status") or "")
            if status:
                state["status"] = status
        try:
            self.clipEvent.emit(ev)
        except Exception:
            pass

    def _on_clip_event(self, event: dict) -> None:
        """写盘线程回调：转发到主线程，失败不能影响检测。"""
        self._on_clip_event_view(str(getattr(self.pipe, "primary_id", "")),
                                 event)

    def _emit_alarm(self, level: str, kind: str, text: str, t: float,
                    key: str = "") -> None:
        key = str(key or kind)
        allow, repeat = self._alarm_throttle.allow(key, float(t), level)
        if not allow:
            entry = self._alarm_entries.get(key)
            if entry is not None:
                entry["repeat"] = int(repeat)
                entry["last_t"] = round(float(t), 3)
            return
        entry = {
            "t": round(float(t), 3),
            "t_rel": round(max(0.0, float(t) - self._cycle_t0), 3),
            "level": str(level), "kind": str(kind), "text": str(text),
            "repeat": int(repeat),
        }
        self._alarm_entries[key] = entry
        if self._cycle_active:
            self._cycle_alarms.append(entry)
        self.alarm.emit(level, text)
        self.alarmEvent.emit(entry)

    def _sample_cycle(self, state, steps: list[StepView],
                      snap: LiveSnapshot, track_res) -> None:
        if not self._cycle_active:
            return
        if state.time - self._last_sample_t < 0.20:
            return
        self._last_sample_t = state.time
        row = {
            "t": round(float(state.time), 3),
            "cycle_t": round(max(0.0, float(state.time) - self._cycle_t0), 3),
            "inliers": int(snap.inliers),
            "track_ok": int(bool(snap.track_ok)),
            "marked": int(snap.marked),
            "rings": int(snap.rings),
            "vacuum_cov": round(float(snap.vacuum_cov), 4),
            "fg_ratio": round(float(snap.fg_ratio), 4),
            "current": str(snap.current_key or ""),
        }
        if snap.marker_state:
            row["marker:state"] = str(snap.marker_state)
            row["marker:rms"] = round(float(snap.marker_rms), 3)
            row["marker:ids"] = ";".join(str(v) for v in (snap.marker_ids or ()))
            row["marker:stable"] = int(bool(snap.marker_stable))
            row["marker:corner_window"] = int(bool(snap.marker_corner_window))
            row["marker:samples"] = int(snap.marker_samples)
            row["marker:tstd"] = round(float(snap.marker_t_std), 3)
            row["marker:rstd"] = round(float(snap.marker_r_std), 3)
            row["marker:dwell_s"] = round(float(snap.marker_dwell_s), 3)
            row["marker:tip_stable"] = int(bool(snap.marker_tip_stable))
            row["marker:tip_dev"] = round(float(snap.marker_tip_dev), 3)
            if snap.marker_tip:
                row["marker:cx"] = round(float(snap.marker_tip[0]), 1)
                row["marker:cy"] = round(float(snap.marker_tip[1]), 1)
        st = self._flow_state
        if st is not None and self._flow_gate is not None:
            row["gate:state"] = str(st.state)
            row["gate:present"] = int(bool(st.present))
            row["gate:area"] = round(float(st.area_ratio), 4)
            row["gate:cx"] = round(float(st.centroid[0]), 1)
            row["gate:cy"] = round(float(st.centroid[1]), 1)
            row["gate:dir_ok"] = int(bool(st.direction_ok))
        for view in steps:
            row[f"step:{view.id}:progress"] = round(float(view.progress), 4)
            row[f"step:{view.id}:status"] = str(view.status)
        self._cycle_signals.append(row)

    def _maybe_finish_cycle(self, state) -> None:
        if not state.finished or self._cycle_emitted or not self._cycle_active:
            return
        if self._clip_finish_t is None:
            self._clip_finish_t = float(state.time)      # 开始后录
        required = [v for v in self._last_steps if v.enabled and v.required]
        result = "ok" if (required and all(v.status == "ok" for v in required)) else "ng"
        self._emit_cycle(result, state)

    def _finish_cycle(self, aborted: bool, reason: str = "") -> None:
        if not self._cycle_active or self._cycle_emitted:
            return
        state = self._last_state
        if state is None:
            self._reset_cycle()
            return
        required = [v for v in self._last_steps if v.enabled and v.required]
        all_ok = bool(required) and all(v.status == "ok" for v in required)
        if all_ok:
            result = "ok"
        elif aborted:
            result = "partial" if reason in ("stop", "manual") else "incomplete"
        else:
            result = "ng"
        # 手动停止时一个工步结论都没有：试跑/空转，单列，不算中断也不进良率。
        # flow 例外：产品确实到位过（含提前离开/视频结束/视角失效），必须记
        # “未完成”，不能降成试跑。
        flow_real = bool(self._flow_arrive_t)
        if (result in ("partial", "incomplete")
                and reason != "flow_exit"
                and not flow_real
                and not cycle_concluded(self._last_steps)):
            result = "idle"
        self._emit_cycle(result, state, reason=reason)

    def _emit_cycle(self, result: str, state, reason: str = "") -> None:
        self._cycle_emitted = True
        t0 = float(self._cycle_t0 or 0.0)
        steps = []
        required_done = 0
        required_total = 0
        steps_done = 0
        steps_total = 0
        for view in self._last_steps:
            start_abs = float(view.started_at) if view.started_at >= 0 else t0
            done_abs = float(view.marked_at) if view.marked_at > 0 else None
            started_s = (max(0.0, start_abs - t0) if view.started_at >= 0 else None)
            done_at_s = (max(0.0, done_abs - t0) if done_abs is not None else None)
            elapsed = float(view.elapsed or 0.0)
            if view.status == "ok":
                steps_done += 1
                if view.enabled and view.required:
                    required_done += 1
            if view.enabled and view.required:
                required_total += 1
            if view.enabled:
                steps_total += 1
            step_row = {
                "id": view.id, "name": view.name, "detector": view.detector,
                "status": view.status, "progress": round(float(view.progress), 4),
                "detail": view.detail, "timeout_s": float(view.timeout_s),
                "started_at_s": (round(started_s, 3) if started_s is not None else None),
                "done_at_s": (round(done_at_s, 3) if done_at_s is not None else None),
                "elapsed": round(elapsed, 3),
                "late": bool(view.late), "tolerated": bool(view.tolerated),
                "forced": bool(view.forced), "manual": bool(view.manual),
                "manual_by": str(view.manual_by or ""),
                "manual_by_id": str(getattr(view, "manual_by_id", "") or ""),
                "manual_reason": str(view.manual_reason or ""),
                "manual_reason_code": str(
                    getattr(view, "manual_reason_code", "") or ""),
                "manual_at_s": (round(max(0.0, float(view.manual_at) - t0), 3)
                                if view.manual and view.manual_at > 0 else None),
                "manual_shift": str(getattr(view, "manual_shift", "") or ""),
                "manual_shift_id": str(
                    getattr(view, "manual_shift_id", "") or ""),
                "source": str(getattr(view, "source", "") or ""),
                "fusion": str(getattr(view, "fusion", "primary") or "primary"),
                "assigned_views": list(getattr(view, "assigned_views", []) or []),
                "view_evidence": dict(getattr(view, "view_evidence", {}) or {}),
            }
            thumb = self._step_thumbs.get(view.id)
            if thumb:
                step_row.update(thumb)
            steps.append(step_row)
        cycle_time = float(state.cycle_time or 0.0)
        if cycle_time <= 0:
            cycle_time = max(0.0, float(state.time) - t0)
        # 录像策略：ng 模式下本轮 OK 就丢弃文件；抽样模式在开始时已经决定不录。
        keep_video = bool(self._clip_rel) and bool(self._clip_keep)
        if (keep_video and self._clip_cfg.policy == "ng"
                and result == "ok"):
            keep_video = False
            self._close_clip(keep=False)
        video_file = self._clip_rel if keep_video else ""
        videos = []
        for vid, cstate in self._clip_states.items():
            rel = str(cstate.get("file") or "")
            videos.append({
                "camera_id": str(vid),
                "name": str(cstate.get("name") or vid),
                "file": rel,
                "status": (str(cstate.get("status") or "recording")
                           if rel else "none"),
                "start_s": round(float(cstate.get("t0", self._clip_t0)), 3),
                "end_s": round(float(state.time), 3),
            })
        manual_steps = [s for s in steps if s.get("manual")]
        summary = {
            "id": self._record_id,
            "created_at": self._cycle_start_wall or
                          datetime.now().astimezone().isoformat(timespec="seconds"),
            "station_id": self.station.id,
            "station_name": self.station.name,
            "recipe_id": self.recipe.id,
            "recipe_name": self.recipe.name,
            "recipe_version": self.recipe.version,
            "recipe_revision": int(self.recipe.revision),
            "calibration_id": self.calib.id,
            "source": str(getattr(self.pipe, "source_desc", "")),
            "source_time_start": round(t0, 3),
            "source_time_end": round(float(state.time), 3),
            "result": result,
            "required_done": required_done,
            "required_total": required_total,
            "steps_done": steps_done,
            "steps_total": steps_total,
            "manual_count": len(manual_steps),
            "manual_by": sorted({s.get("manual_by", "") for s in manual_steps
                                 if s.get("manual_by")}),
            "manual_by_ids": sorted({s.get("manual_by_id", "")
                                     for s in manual_steps
                                     if s.get("manual_by_id")}),
            "manual_shifts": sorted({s.get("manual_shift", "")
                                     for s in manual_steps
                                     if s.get("manual_shift")}),
            "manual_reasons": sorted({s.get("manual_reason", "")
                                      for s in manual_steps
                                      if s.get("manual_reason")}),
            "manual_reason_codes": sorted(
                {s.get("manual_reason_code", "") for s in manual_steps
                 if s.get("manual_reason_code")}),
            "manual_steps": [
                {"id": s.get("id", ""), "name": s.get("name", ""),
                 "by": s.get("manual_by", ""),
                 "by_id": s.get("manual_by_id", ""),
                 "shift": s.get("manual_shift", ""),
                 "shift_id": s.get("manual_shift_id", ""),
                 "reason": s.get("manual_reason", ""),
                 "reason_code": s.get("manual_reason_code", ""),
                 "at_s": s.get("manual_at_s")} for s in manual_steps],
            "cycle_time_s": round(cycle_time, 3),
            "started_at": self._cycle_start_wall or
                          datetime.now().astimezone().isoformat(timespec="seconds"),
            "ended_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "operator": self._cycle_operator,
            "operator_id": self._cycle_operator_id,
            "shift": self._cycle_shift,
            "shift_id": self._cycle_shift_id,
            "detail": reason,
            "flow_real": bool(self._flow_arrive_t),
            "video_file": video_file,
            "videos": videos,
            "video_start_s": round(float(self._clip_t0), 3),
            "video_end_s": round(float(state.time), 3),
            "video_status": "recording" if video_file else "none",
            "recipe_snapshot": self._recipe_snapshot,
            "calibration_snapshot": self._calibration_snapshot,
            "station_snapshot": self._station_snapshot,
            "steps": steps,
            "alarms": list(self._cycle_alarms),
            "signals": self._cycle_signals,
            "flow": self._flow_summary(state),
        }
        if result == "ok":
            self.cycleDone.emit(summary)
        else:
            self.cycleAborted.emit(summary)
        label = {"ok": "完成", "ng": "NG", "partial": "中断",
                 "incomplete": "未完成", "idle": "试跑"}.get(result, result)
        self.logLine.emit(f"本轮{label} · {cycle_time:.1f}s · "
                          f"{required_done}/{required_total} 工步")

    def _flow_summary(self, state) -> dict:
        """记录里的流向门控证据；非 flow 模式返回空字典。"""
        gate = self._flow_gate
        if gate is None:
            return {}
        cfg = gate.cfg
        st = self._flow_state
        t0 = float(self._cycle_t0 or 0.0)

        def _rel(value: float) -> float | None:
            if not value:
                return None
            return round(max(0.0, float(value) - t0), 3)

        return {
            "direction": str(cfg.direction),
            "direction_label": cfg.window_label(),
            "dir_check": str(cfg.dir_check),
            "arrive_mode": str(cfg.arrive_mode),
            "gate_view": str(self._flow_gate_view),
            "window": [int(v) for v in gate.window],
            "window_norm": [round(float(v), 6)
                            for v in (st.window_norm if st is not None else ())],
            "arrive_t": round(float(self._flow_arrive_t), 3)
            if self._flow_arrive_t else None,
            "arrive_t_rel": _rel(self._flow_arrive_t),
            "depart_t": round(float(self._flow_depart_t), 3)
            if self._flow_depart_t else None,
            "depart_t_rel": _rel(self._flow_depart_t),
            "travel_px": round(float(gate.last_travel_px), 1),
            "angle_deg": round(float(gate.last_angle_deg), 1),
            "area_ratio": round(float(gate.last_area_ratio), 4),
            "settled": bool(gate.last_settled),
            "direction_ok": bool(gate.last_direction_ok),
            "events": list(self._flow_events),
        }

    # ------------------------------------------------------ 顺序态 -> 展示
    def _sequence_views(self, state) -> tuple[list[StepView], str]:
        steps: list[StepView] = []
        cur_key = ""
        for index, step_def in enumerate(self.recipe.steps, start=1):
            key = step_def.step_key()
            stat = state.steps.get(step_def.id)
            view = StepView(id=step_def.id, key=key,
                            name=(stat.name if stat is not None
                                  else step_def.display_name(index)),
                            detector=str(step_def.detector),
                            enabled=step_def.enabled, required=step_def.required,
                            timeout_s=float(step_def.timeout_s))
            if stat is None:
                view.status = "skip"
                steps.append(view)
                continue
            view.progress = float(stat.progress)
            view.detail = stat.detail
            view.marked_at = float(stat.done_at)
            view.started_at = float(stat.started_at)
            view.status = stat.status
            ev = self._view_evidence.get(step_def.id) or {}
            view.source = str(ev.get("source", "") or "")
            view.fusion = str(getattr(step_def, "fusion", "primary") or "primary")
            view.assigned_views = [str(v) for v in (step_def.views or [])
                                   if str(v).strip()]
            view.view_evidence = dict(ev)
            view.late = bool(stat.late)
            view.tolerated = bool(stat.tolerated)
            view.forced = bool(stat.forced)
            view.manual = bool(getattr(stat, "manual", False))
            view.manual_by = str(getattr(stat, "manual_by", ""))
            view.manual_by_id = str(getattr(stat, "manual_by_id", ""))
            view.manual_reason = str(getattr(stat, "manual_reason", ""))
            view.manual_reason_code = str(
                getattr(stat, "manual_reason_code", ""))
            view.manual_shift = str(getattr(stat, "manual_shift", "") or "")
            view.manual_shift_id = str(
                getattr(stat, "manual_shift_id", "") or "")
            view.manual_at = float(getattr(stat, "manual_at", 0.0) or 0.0)
            if stat.done:
                view.elapsed = max(0.0, stat.done_at - stat.started_at) \
                    if stat.started_at >= 0 else 0.0
            elif stat.status in ("ing", "ng") and stat.started_at >= 0:
                view.elapsed = max(0.0, state.time - stat.started_at)
            if state.current == step_def.id:
                cur_key = key
            steps.append(view)
        return steps, cur_key

    # ------------------------------------------------------ 旧态兼容
    def _legacy_views(self, state) -> tuple[list[StepView], str]:
        cur_key = self._key_of(state.current)
        steps: list[StepView] = []
        last_done_at = 0.0
        for step_def in self.recipe.steps:
            key = step_def.step_key()
            stat = state.steps.get(KEY_TO_STEP.get(key))
            view = StepView(id=step_def.id, key=key, name=step_def.display_name(
                len(steps) + 1), detector=str(step_def.detector),
                enabled=step_def.enabled,
                required=step_def.required, timeout_s=float(step_def.timeout_s))
            if stat is None:
                view.status = "skip"
                steps.append(view)
                continue
            view.progress = float(stat.progress)
            view.detail = stat.detail
            view.marked_at = float(stat.done_at)
            view.started_at = float(getattr(stat, "started_at", -1.0))
            view.manual = bool(getattr(stat, "manual", False))
            view.manual_by = str(getattr(stat, "manual_by", ""))
            view.manual_by_id = str(getattr(stat, "manual_by_id", ""))
            view.manual_reason = str(getattr(stat, "manual_reason", ""))
            view.manual_reason_code = str(
                getattr(stat, "manual_reason_code", ""))
            view.manual_shift = str(getattr(stat, "manual_shift", "") or "")
            view.manual_shift_id = str(
                getattr(stat, "manual_shift_id", "") or "")
            view.manual_at = float(getattr(stat, "manual_at", 0.0) or 0.0)
            if not step_def.enabled:
                view.status = "skip"
            elif stat.done:
                view.status = "ok"
                view.elapsed = max(0.0, stat.done_at - last_done_at)
                last_done_at = stat.done_at
            elif key == cur_key:
                view.status = "ing"
                view.elapsed = max(0.0, state.time - last_done_at)
            else:
                view.status = "wait"
            steps.append(view)
        return steps, cur_key

    @staticmethod
    def _key_of(step) -> str:
        for key, enum in KEY_TO_STEP.items():
            if enum == step:
                return key
        return ""

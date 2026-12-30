"""主流水线：运动跟踪 -> 工件平面透视矫正 -> 四个检测器 -> 状态机 -> HUD 输出。

坐标链路
--------
原视频帧 --(LK+ORB 稳像, 逐帧)--> 参考帧视角 --(工件平面单应)--> 矫正正视图
所有判定在矫正图中以轴对齐矩形完成；显示时再映射回原帧画斜四边形。
"""
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detectors import (CornerShimDetector, DustCoverageDetector, EdgeCheckpointDetector,
                        EdgeStickerDetector, EdgeSweepDetector, WeldMarkDetector)
from .fsm import ProcessFsm, ProcessState, Step
from .hud import Hud
from .multiview import (items_from_checkpoint_states, items_from_corner_states,
                        items_from_dust_items, items_from_edge_states,
                        items_from_ring_states, items_from_sticker_states)
from .roi import RoiConfig
from .sequence import SequenceFsm
from .tracking import SceneTracker

try:                                    # 配置层是可选的：没有配置时沿用检测器默认参数
    from .config.schema import coerce_params, ctor_kwargs
except ImportError:                     # pragma: no cover
    def ctor_kwargs(_func, params):
        return dict(params or {})

    def coerce_params(_detector, params):
        return dict(params or {}), []

_DETECTOR_CLASSES = {
    "corner_shim": CornerShimDetector,
    "edge_sweep": EdgeSweepDetector,
    "edge_sticker": EdgeStickerDetector,
    "edge_checkpoint": EdgeCheckpointDetector,
    "weld_mark": WeldMarkDetector,
    "dust_coverage": DustCoverageDetector,
}

# 配置里的工步键名 -> 状态机的工序枚举（界面/配方用字符串，内部用枚举）
_STEP_KEYS = {"corners": Step.CORNERS, "edges": Step.EDGES,
              "weld": Step.WELD, "vacuum": Step.VACUUM}


def _params(detector: str, detector_params: dict) -> dict:
    """把配方里的参数清洗后喂给检测器构造；未知键与越界值不会传下去。"""
    cls = _DETECTOR_CLASSES.get(detector)
    if cls is None:
        return {}
    clean, _ = coerce_params(detector, (detector_params or {}).get(detector, {}))
    return ctor_kwargs(cls.__init__, clean)


class MonoCapture:
    """把任意 VideoCapture 包成“黑白相机”：读帧后转灰度再回填三通道。

    这样现有检测器（期望 BGR/HSV）不用改接口；颜色判据会看到 R=G=B，
    由各检测器自己的 ``mono`` 分支接管。注意它不等价于真实黑白传感器：
    没有额外灵敏度、没有无 Bayer 的锐度，只用于算法验证和灰度回放。
    """

    def __init__(self, cap) -> None:
        self._cap = cap
        self.mono = True

    def read(self, timeout: float | None = None):
        if timeout is not None and getattr(self._cap, "is_hik", False):
            ok, frame = self._cap.read(timeout=timeout)
        else:
            ok, frame = self._cap.read()
        if ok and frame is not None and getattr(frame, "ndim", 0) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return ok, frame

    def __getattr__(self, name):
        return getattr(self._cap, name)


def _open_capture(src, settings: dict | None = None):
    """按工位配置打开采集；source=hik 走 MVS SDK，其余走 OpenCV。"""
    settings = dict(settings or {})
    if str(settings.get("source") or "").lower() == "hik":
        from .hik_capture import HikCapture
        return HikCapture(settings)
    if isinstance(src, str) and "://" in src:
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000]
        read_timeout = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
        if read_timeout is not None:
            params += [read_timeout, 5000]
        try:
            return cv2.VideoCapture(src, cv2.CAP_FFMPEG, params)
        except Exception:                          # 老版本没有该重载
            return cv2.VideoCapture(src)
    backend = str(settings.get("backend", "auto") or "auto").lower()
    flag = None
    if backend == "dshow":
        flag = getattr(cv2, "CAP_DSHOW", None)
    elif backend == "msmf":
        flag = getattr(cv2, "CAP_MSMF", None)
    if flag is not None and isinstance(src, int):
        try:
            return cv2.VideoCapture(src, flag)
        except (TypeError, cv2.error):
            pass
    return cv2.VideoCapture(src)


def _apply_capture_settings(cap, settings: dict | None) -> dict:
    """把工位里的相机参数真正写到 VideoCapture 上，并回读实际值。

    OpenCV 对曝光/白平衡的枚举值因后端而异，而且不少相机静默忽略设置。
    这里不假设成功：能设的设，设完回读；请求值与实际值不一致时写进
    ``notes``，界面据此提示，而不是让用户以为改了就生效。
    """
    settings = dict(settings or {})
    src_type = str(settings.get("source") or "")
    if getattr(cap, "is_hik", False):
        # 海康相机在 HikCapture 构造时已下发参数并回读，这里直接返回状态。
        status = dict(getattr(cap, "camera_status", {}) or {})
        status.setdefault("source", "hik")
        status.setdefault("notes", [])
        return status
    requested = {
        "width": int(settings.get("width") or 0),
        "height": int(settings.get("height") or 0),
        "fps": float(settings.get("fps") or 0.0),
        "lock_exposure": bool(settings.get("lock_exposure", False)),
        "exposure": float(settings.get("exposure") or 0.0),
        "lock_white_balance": bool(settings.get("lock_white_balance", False)),
    }
    notes: list[str] = []
    applied = False
    if src_type == "device":
        applied = True
        # 多路 1080p 先设 MJPG，再设分辨率/FPS；否则很多 UVC 会退回 YUY2
        # 导致带宽不足、实际帧率掉到个位数。
        fourcc = str(settings.get("fourcc") or "").strip()
        if fourcc:
            try:
                code = fourcc[:4].ljust(4)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*code))
            except Exception:
                notes.append(f"FOURCC {fourcc} 设置失败")
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE,
                    max(1, int(settings.get("buffer_size", 1) or 1)))
        except Exception:
            pass
        if requested["width"] > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested["width"])
        if requested["height"] > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested["height"])
        if requested["fps"] > 0:
            cap.set(cv2.CAP_PROP_FPS, requested["fps"])
        try:
            backend = str(cap.getBackendName() or "")
        except Exception:
            backend = ""
        try:
            if requested["lock_exposure"]:
                manual = 1.0 if ("DSHOW" in backend.upper()
                                 or "MSMF" in backend.upper()) else 0.25
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
                cap.set(cv2.CAP_PROP_EXPOSURE, requested["exposure"])
            else:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            if requested["lock_white_balance"]:
                cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            else:
                cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        except Exception:
            notes.append("相机不支持曝光/白平衡设置")
    actual = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
        "exposure": float(cap.get(cv2.CAP_PROP_EXPOSURE) or 0.0),
        "auto_wb": float(cap.get(cv2.CAP_PROP_AUTO_WB) or 0.0),
        "fourcc": "",
    }
    try:
        code = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        actual["fourcc"] = "".join(chr((code >> (8 * i)) & 0xFF)
                                   for i in range(4)).strip("\x00")
    except Exception:
        pass
    if src_type == "device":
        for key, label in (("width", "宽度"), ("height", "高度"), ("fps", "帧率")):
            want = requested[key]
            got = actual[key]
            if want and abs(float(got) - float(want)) > max(1.0, abs(float(want)) * 0.01):
                notes.append(f"{label}请求 {want:g}，实际 {got:g}")
        want_fourcc = str(settings.get("fourcc") or "").strip()
        if want_fourcc and actual["fourcc"]:
            if actual["fourcc"].upper() != want_fourcc.upper():
                notes.append(f"FOURCC 请求 {want_fourcc}，实际 {actual['fourcc']}")
        if requested["lock_exposure"]:
            if abs(actual["exposure"] - requested["exposure"]) > 0.01:
                notes.append(f"曝光请求 {requested['exposure']:g}，"
                             f"实际 {actual['exposure']:g}")
        if requested["lock_white_balance"] and actual["auto_wb"] > 0.01:
            notes.append("白平衡自动模式未能关闭")
    return {"source": src_type, "requested": requested,
            "actual": actual, "applied": applied, "notes": notes}


@dataclass
class PipelineConfig:
    video: str = "参考视频.mp4"
    roi_path: str = "config/roi.json"
    scale: float = 0.5               # 稳像跟踪的降采样倍率
    start: float | None = None       # 起始时间（秒），None = 从 0 开始
    limit: float | None = None       # 只处理前 N 秒
    stride: int = 1                  # 每 N 帧处理一次（加速预览）
    strict: bool = False             # 工序严格顺序
    show: bool = False               # 是否实时显示窗口
    view: str = "raw"                # raw | stable（显示原帧+叠加 或 矫正视图）
    track_extra: bool = True         # 是否为参考帧之前的片段做反向跟踪
    log_csv: str | None = None
    out_scale: float = 1.0           # 输出视频缩放（1.0=原分辨率；0.667≈1280x720）
    vac_start_ratio: float = 0.9     # 兼容旧路径：只在焊环全部完成后才累计吸尘热力图
    warmup_frames: int = 12          # 角位基线/背景建模的预热帧数
    corner_need: int = 3             # 四角工步完成所需“已拆”角数（配方 complete.need）
    weld_unlock_fallback_s: float = 0.0   # 前序工序未明确完成时不强行解锁焊环工序
    # ---- 配置驱动（由 scope/config 层填充；留空则用检测器自带默认值）----
    detector_params: dict = field(default_factory=dict)   # {"weld_mark": {...}}
    step_plan: list = field(default_factory=list)          # 顺序执行计划（StepPlan 列表）
    step_names: dict = field(default_factory=dict)        # {"weld": "步骤3 ..."}
    hud_flags: dict = field(default_factory=dict)         # {"panel":True,"show_rings":True}
    tracking: dict = field(default_factory=dict)           # 跟踪参数覆盖（来自工位配置）
    roi_data: dict | None = None     # 直接传入 ROI 配置字典（跳过 roi_path 读文件）
    source: object | None = None     # 直接指定视频源（设备号 / RTSP），默认用 video
    ref_time: float | None = None    # 覆盖参考帧时间
    camera_settings: dict = field(default_factory=dict)  # 工位相机参数（打开后下发）
    mono: bool = False               # True=黑白/灰度识别；也可由 camera_settings["mono"] 指定
    marker: dict = field(default_factory=dict)  # 相机标记定位（CameraConfig.marker）
    # ---- 多视角 ----
    view_id: str = ""                # 视角 id（CameraConfig.id / CalibrationView.camera_id）
    assigned_steps: tuple | None = None   # 本视角负责的工步；None=全部，空=不负责
    detector_whitelist: tuple | None = None  # 本视角检测器；None=全部，空=不跑
    reference_image: str = ""        # 参考帧图片；优先于从 cap seek 参考时间
    multi_view: bool = False         # True=不更新本地 FSM，由全局引擎融合

    def effective_source(self):
        return self.video if self.source is None else self.source


@dataclass
class ViewProcessResult:
    """单视角一帧的处理结果；多视角融合层只依赖这个结构。"""
    view_id: str = ""
    rect: object = None
    corners: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    rings: list = field(default_factory=list)
    state: object = None
    vac_cov: float = 0.0
    signals: dict = field(default_factory=dict)   # step_id -> {progress,done,detail,items}
    active_steps: set = field(default_factory=set)
    track_ok: bool = True
    inliers: int = 0
    points: int = 0
    scale: float = 1.0
    angle: float = 0.0
    t: float = 0.0


@dataclass
class FrameSignals:
    t: float = 0.0
    marked: int = 0
    rings: int = 0
    edge_cov: list = field(default_factory=list)
    corner_ok: int = 0
    vacuum_cov: float = 0.0
    fg_ratio: float = 0.0
    vac_active: int = 0
    head_tip: tuple | None = None
    head_state: str = ""
    head_conf: float = 0.0
    head_stage: str = ""
    # ---- 标记定位（ArUco/AprilTag，可选）----
    marker_state: str = ""
    marker_rms: float = 0.0
    marker_ids: tuple = ()
    marker_tip: tuple | None = None
    marker_stable: bool = False
    marker_corner_window: bool = False
    marker_dwell_s: float = 0.0
    marker_tip_stable: bool = False
    marker_tip_dev: float = 0.0
    track_ok: bool = True


class ScopePipeline:
    """工序识别流水线。"""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.view_id = str(cfg.view_id or "")
        self.multi_view = bool(cfg.multi_view)
        self._active_override: set | None = None
        # 产品未到位时只做影子评估：检测器仍更新基线/显示，但不累计完成证据，
        # 工序 FSM 也不推进（避免门控/超时在到位前开始计时）。
        self.evidence_enabled = True
        self.roi = RoiConfig(cfg.roi_data) if cfg.roi_data else RoiConfig.load(cfg.roi_path)
        src = cfg.effective_source()
        self.cap = _open_capture(src, cfg.camera_settings)
        if not self.cap.isOpened():
            raise SystemExit(f"无法打开视频源 {src!r}")
        self.camera_status = _apply_capture_settings(self.cap, cfg.camera_settings)
        self.mono = bool(cfg.mono or (cfg.camera_settings or {}).get("mono"))
        if self.mono:
            self.cap = MonoCapture(self.cap)
            self.camera_status["mono"] = True
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        ref_time = self.roi.reference_time if cfg.ref_time is None else cfg.ref_time
        self.ref_frame_index = max(0, int(round(ref_time * self.fps)))

        self.ref_frame = None
        if cfg.reference_image:
            # 实时相机没有“26.4s 参考帧”可 seek；用标定时抓的图片做 tracker 模板。
            # 中文路径下 cv2.imread 在 Windows 上可能失败，统一用 imdecode。
            try:
                buf = np.fromfile(str(cfg.reference_image), dtype=np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
            except (OSError, ValueError):
                img = None
            if img is None:
                raise SystemExit(f"无法读取参考帧图片 {cfg.reference_image!r}")
            want = tuple(int(v) for v in self.roi.frame_size)
            got = (int(img.shape[1]), int(img.shape[0]))
            if want and want != got:
                raise SystemExit(
                    f"参考帧图片尺寸 {got[0]}x{got[1]} 与标定 frame_size "
                    f"{want[0]}x{want[1]} 不一致：{cfg.reference_image}")
            self.ref_frame = img
            self.ref_frame_index = 0
            self.size = got
        if self.ref_frame is None:
            self.ref_frame = self._read_frame(self.ref_frame_index)
            if self.ref_frame is None:             # 实时相机没有 seek 概念，退回当前帧
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
                if not ok:
                    raise SystemExit("无法读取参考帧")
                self.ref_frame = frame
                self.ref_frame_index = 0
        self.tracker = SceneTracker(self.ref_frame, **ctor_kwargs(
            SceneTracker.__init__, {"scale": cfg.scale, **cfg.tracking}))
        # 预热跟踪器首次调用的 LK / 角点检测 / ORB 直配路径，避免开跑后
        # 第 1~2 帧出现 70~300ms 的一次性卡顿（每次构建只做一次）。
        try:
            self.tracker.warmup()
        except Exception:                             # noqa: BLE001
            pass

        # ---- 标记定位（可选）：每路相机独立，默认关闭 ----
        # 标记必须在原始帧上检测；尖端再按 H_board @ frame_to_ref 映射到矫正图。
        self.marker = None
        self._marker_loc = None
        self._marker_tip_rect = None
        self._marker_axis_rect = None
        self._marker_diag: dict = {}
        self._marker_fail_logged = False
        self._marker_step_since: dict[str, float] = {}
        marker_cfg = dict(cfg.marker or {})
        if (marker_cfg and
                bool(marker_cfg.get("enable", marker_cfg.get("enabled", False))) and
                str(marker_cfg.get("role") or "shadow").lower() != "off"):
            try:
                from .marker_tool import MarkerToolLocalizer
                self.marker = MarkerToolLocalizer(marker_cfg,
                                                  frame_size=self.size)
                if not self.marker.enabled:
                    print(f"  标记定位未启用：{self.marker.disabled_reason}")
                    self.marker = None
                else:
                    print(f"  标记定位：{self.marker.info()}")
            except Exception as exc:                  # noqa: BLE001
                print(f"  标记定位不可用：{exc}")
                self.marker = None


        dp = cfg.detector_params or {}
        self.plan = list(cfg.step_plan or [])
        self.assigned_steps = ({p.id for p in self.plan}
                               if cfg.assigned_steps is None
                               else {str(x) for x in cfg.assigned_steps})
        self.detector_whitelist = ({p.detector for p in self.plan}
                                   if cfg.detector_whitelist is None
                                   else {str(x) for x in cfg.detector_whitelist})
        self.seq = SequenceFsm(self.plan) if self.plan else None
        if self.plan:
            # 配方里的 complete.need 是唯一完成判据：启动时注入检测器，
            # 避免“参数里一个阈值、complete 里又一个阈值”两处打架。
            plan_params: dict[str, dict] = {}
            for p in self.plan:
                params = dict(p.params or {})
                mode = str(p.complete.mode)
                if p.detector == "edge_sweep" and mode == "coverage":
                    params["cover_need"] = float(p.complete.need)
                elif p.detector == "weld_mark" and mode == "ratio":
                    params["min_marked_ratio"] = float(p.complete.need)
                elif p.detector == "dust_coverage" and mode == "coverage":
                    params["cover_need"] = float(p.complete.need)
                if self.mono and p.detector == "edge_checkpoint":
                    # 黑白没有手套色，关卡改走 MOG2 运动源（同一套几何/关卡）
                    params["source"] = "motion"
                plan_params[p.detector] = params
            dp = {**dp, **plan_params}
        corner_params = _params("corner_shim", dp)
        # 参考视图的缩放必须和 tracker 实际使用的缩放一致（可能被工位跟踪参数覆盖）
        corner_params.setdefault("ref_scale", float(self.tracker.scale))
        self.corners = CornerShimDetector(self.roi, mono=self.mono, **corner_params)
        self.edges = EdgeSweepDetector(self.roi, **_params("edge_sweep", dp))
        self.sticker = EdgeStickerDetector(self.roi, mono=self.mono,
                                           **_params("edge_sticker", dp))
        self.edge_ck = EdgeCheckpointDetector(self.roi, **_params("edge_checkpoint", dp))
        self.weld = WeldMarkDetector(self.roi, **_params("weld_mark", dp))
        self.vacuum = DustCoverageDetector(self.roi, mono=self.mono,
                                           **_params("dust_coverage", dp))
        if self.marker is not None:
            apply_to = set(self.marker.apply_to or {"dust_coverage"})
            if "dust_coverage" in apply_to:
                self.vacuum.set_marker_role(self.marker.role)
        # 文件源通常带音轨：用吸尘器电机特征音做“正在吸尘”的硬门控；
        # 实时相机没有音轨时自动回退视觉锁定（或旧逻辑）。
        self.audio_gate = None
        if (int(getattr(self.vacuum, "audio_mode", 0))
                and "dust_coverage" in self.detector_whitelist):
            src = cfg.effective_source()
            try:
                is_file = bool(src) and os.path.isfile(str(src))
            except (TypeError, ValueError):
                is_file = False
            if is_file:
                try:
                    from .audio_gate import make_audio_gate
                    gate = make_audio_gate(
                        str(src),
                        tone_hz=float(getattr(self.vacuum, "audio_tone_hz", 697.0)),
                        spike_ratio=float(getattr(self.vacuum, "audio_spike_ratio", 1000.0)),
                        on_ratio=float(getattr(self.vacuum, "audio_on_ratio", 6.0)),
                        hold_s=float(getattr(self.vacuum, "audio_hold_s", 0.2)))
                except Exception as exc:              # noqa: BLE001
                    gate = None
                    print(f"  音频门控不可用：{exc}")
                if gate is not None:
                    self.vacuum.set_audio_gate(gate)
                    self.audio_gate = gate
                    print(f"  {gate.info()}")
        # 关卡序列需要手部位置：只在配方真的用到 edge_checkpoint 时创建，
        # 避免给不用的工位增加每帧开销。
        self.hand_target = None
        if "edge_checkpoint" in self.detector_whitelist:
            try:
                from .targets import HandTarget
                self.hand_target = HandTarget({"mono": int(self.mono)})
                if self.mono:
                    self.hand_target.set_work_area(self.roi.board_quad)
            except Exception:                     # 目标层不可用时退化为 motion
                self.hand_target = None
        if self.mono and self.hand_target is not None:
            # 吸尘的 NozzleTarget 复用同一个灰度手部检测，避免重复 MOG2/中值
            self.vacuum.set_hand_target(self.hand_target)
        self.fsm = ProcessFsm(strict=cfg.strict, corner_need=cfg.corner_need)
        self.hud = Hud(self.roi, **ctor_kwargs(Hud.__init__, cfg.hud_flags))
        if cfg.step_names:                         # 配方里的工步名同步到画面面板
            for key, name in cfg.step_names.items():
                self.hud.step_names[_STEP_KEYS.get(key, key)] = name
        self.show_heat = True                      # 叠加层开关（界面可实时切换）
        self._vac_active = False
        self._weld_unlocked = False
        self._weld_unlock_t = 0.0
        self._frames_seen = 0
        self._warmup = 0
        self._active_prev: set[str] = set()        # 上一帧真正计数的检测器
        # 焊环解锁前的干净帧缓存：文件源从 0s 播放时，开头工件还没就位，
        # 检测器自建基线会是一张拖影图；解锁瞬间用最近的静止干净帧重建，
        # 等价于人工截一张“没画线”的参考图，但不写死任何时刻。
        self._weld_ref_frames: deque = deque(maxlen=max(8, self.weld.warmup_frames))
        self._weld_ref_tick = 0

    def reopen_capture(self) -> str:
        """释放并重新打开采集设备（实时相机断流/掉线后的恢复）。

        只替换 ``self.cap``；参考帧、跟踪器、检测器状态保持不变，下一帧
        到来后流水线可继续处理。失败时抛出异常，由调用方决定是否重试。
        """
        old = self.cap
        if old is not None:
            try:
                old.release()
            except Exception:                         # noqa: BLE001
                pass
        src = self.cfg.effective_source()
        cap = _open_capture(src, self.cfg.camera_settings)
        if not cap.isOpened():
            try:
                cap.release()
            except Exception:                         # noqa: BLE001
                pass
            raise RuntimeError(f"无法重新打开视频源 {src!r}")
        status = _apply_capture_settings(cap, self.cfg.camera_settings)
        if self.mono:
            cap = MonoCapture(cap)
            status["mono"] = True
        self.cap = cap
        self.camera_status = status
        return f"{status.get('source') or src} 已重新连接"

    # ------------------------------------------------------------ 显示开关
    def set_display(self, **flags) -> None:
        """运行期切换叠加层（界面用；只改标志位，下一帧生效）。"""
        heat = flags.pop("heat", None)
        if heat is not None:
            self.show_heat = bool(heat)
        for key, val in flags.items():
            if hasattr(self.hud, key):
                setattr(self.hud, key, bool(val))

    def display_flags(self) -> dict:
        return {"panel": self.hud.panel, "rings": self.hud.show_rings,
                "zones": self.hud.show_zones, "labels": self.hud.show_labels,
                "heat": self.show_heat}

    def set_active_steps(self, step_ids) -> None:
        """全局 FSM 下发的“本帧可累计证据”的工步集合。

        多视角模式下每个视角只知道自己负责的工步；全局门控在主线程。
        单相机模式不调用，保持原有 ``self.seq.active_detectors()`` 路径。
        """
        if step_ids is None:
            self._active_override = None
        else:
            self._active_override = {str(x) for x in step_ids}

    def set_evidence_enabled(self, enabled: bool) -> None:
        """流向分件用：产品到位/记录建立前关闭完成证据累计。"""
        self.evidence_enabled = bool(enabled)

    def board_quad_frame(self):
        """当前帧上的工件平面四点（参考帧坐标 -> 当前帧）。"""
        try:
            return self.tracker.ref_points_to_frame(self.roi.board_quad)
        except Exception:
            return None

    def reset_cycle(self) -> None:
        """同一路相机换工件：清空序列、检测器基线与热力图，不重开采集。

        实时相机不能像文件源那样重建 pipeline，否则会重新打开设备；这里
        复用同一个 tracker/参考帧，只把“这一件”的证据清干净，让下一件从头
        建基线。文件源也允许手动分段，但通常用不到。
        """
        if self.seq is not None:
            self.seq.reset()
        self.fsm = ProcessFsm(strict=self.cfg.strict, corner_need=self.cfg.corner_need)
        for obj in (self.corners, self.edges, self.sticker, self.edge_ck,
                    self.weld, self.vacuum, self.hand_target):
            reset = getattr(obj, "reset", None)
            if callable(reset):
                reset()
        self._warmup = 0
        self._vac_active = False
        self._weld_unlocked = False
        self._weld_unlock_t = 0.0
        self._frames_seen = 0
        self._active_prev = set()
        self._weld_ref_frames.clear()
        self._weld_ref_tick = 0
        self._marker_step_since.clear()
        self._marker_loc = None
        self._marker_tip_rect = None
        self._marker_axis_rect = None
        if self.marker is not None:
            reset_marker = getattr(self.marker, "reset", None)
            if callable(reset_marker):
                reset_marker()

    # ------------------------------------------------------------------ 工具
    def _weld_keep_ref(self, rect_bgr: np.ndarray) -> None:
        """焊环未激活时缓存干净帧（隔帧采样，窗口约 1~2s）。"""
        self._weld_ref_tick += 1
        if self._weld_ref_tick % 2 == 0:
            self._weld_ref_frames.append(rect_bgr.copy())

    def _weld_rebuild_ref(self) -> int:
        """解锁瞬间用缓存的干净帧重建焊环基线；返回成功环数。"""
        n = 0
        if len(self._weld_ref_frames) >= 4:
            n = self.weld.rebuild_baseline(list(self._weld_ref_frames))
        self._weld_ref_frames.clear()
        return n

    def _read_frame(self, index: int):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        return frame if ok else None

    def _frame_range(self) -> tuple[int, int]:
        f0 = 0 if self.cfg.start is None else int(self.cfg.start * self.fps)
        f1 = self.total
        if self.cfg.limit is not None:
            f1 = min(f1, int((self.cfg.start or 0) * self.fps) + int(self.cfg.limit * self.fps))
        return max(0, f0), min(self.total, f1)

    # ------------------------------------------------------ 运动跟踪预计算
    def build_tracks(self, verbose: bool = True) -> dict[int, np.ndarray]:
        """预计算每一帧『当前帧 -> 参考帧』的变换矩阵。

        参考帧之后的片段顺序跟踪；之前的片段分块倒序跟踪（避免反复 seek）。
        """
        f0, f1 = self._frame_range()
        tracks: dict[int, np.ndarray] = {self.ref_frame_index: self.tracker.ref_to_frame_matrix().copy() * 0 + np.eye(3)}
        self.tracker.reset(self.ref_frame)

        t0 = time.perf_counter()
        # --- 参考帧向后
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.ref_frame_index)
        idx = self.ref_frame_index
        while idx < f1:
            ok, frame = self.cap.read()
            if not ok:
                break
            self.tracker.update(frame)
            tracks[idx] = self.tracker.frame_to_ref_matrix()
            idx += 1
        if verbose:
            print(f"  正向跟踪 {self.ref_frame_index}~{idx - 1} 完成 "
                  f"({time.perf_counter() - t0:.1f}s)")

        # --- 参考帧向前（分段倒序）
        if self.cfg.track_extra and f0 < self.ref_frame_index:
            self.tracker.reset(self.ref_frame)
            chunk = 240
            end = self.ref_frame_index - 1
            t1 = time.perf_counter()
            while end >= f0:
                start = max(f0, end - chunk + 1)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                frames = []
                for _ in range(end - start + 1):
                    ok, fr = self.cap.read()
                    if not ok:
                        break
                    frames.append(fr)
                for k in range(len(frames) - 1, -1, -1):
                    self.tracker.update(frames[k])
                    tracks[start + k] = self.tracker.frame_to_ref_matrix()
                end = start - 1
            if verbose:
                print(f"  反向跟踪 {f0}~{self.ref_frame_index - 1} 完成 "
                      f"({time.perf_counter() - t1:.1f}s)")

        self.tracker.reset(self.ref_frame)
        return tracks

    # ------------------------------------------------------------ 标记定位
    def _marker_applies(self, active: set) -> bool:
        """本帧是否要跑标记定位；默认只在 apply_to 的检测器激活时跑。"""
        if self.marker is None:
            return False
        apply_to = set(getattr(self.marker, "apply_to", set()) or set())
        only_active = bool((self.cfg.marker or {}).get("only_active", True))
        if only_active and apply_to:
            # 工步完成/未激活时不跑昂贵的标记搜索（HUD 保留上一次定位结果），
            # 避免实时画面被持续拖到几 fps。
            return bool(apply_to & set(active))
        # 配方里只要启用了「电批批头定位」工步，本路相机就一直跑标记定位，
        # 保证工步完成/换件后 HUD 与追溯里仍有批头位置。
        assigned = getattr(self, "assigned_steps", set())
        if any(p.enabled and p.detector == "marker_tip"
               and p.id in assigned for p in getattr(self, "plan", []) or []):
            return True
        return True

    def _update_marker(self, frame: np.ndarray, frame_to_ref,
                       active: set) -> None:
        """原始帧定位 → 尖端映射到矫正图 → 交给吸尘检测器（未启用时零开销）。"""
        self._marker_loc = None
        self._marker_tip_rect = None
        self._marker_axis_rect = None
        self._marker_diag = {"ran": False}
        if not self._marker_applies(active):
            # 工步完成/未激活时不重算定位，也不能保留上一帧的 _marker_loc，
            # 否则渲染会把标记框/批头十字悬空画在旧位置（随着工件移动越偏越远）。
            if self.vacuum is not None:
                self.vacuum.set_marker(None)
            return
        t0 = time.perf_counter()
        try:
            loc = self.marker.locate(frame, frame_idx=self._frames_seen)
        except Exception as exc:                      # noqa: BLE001
            self._marker_diag = {"ran": True,
                                 "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                                 "error": str(exc)[:120]}
            if not self._marker_fail_logged:
                print(f"  [marker] 定位异常：{exc}")
                self._marker_fail_logged = True
            if self.vacuum is not None:
                self.vacuum.set_marker(None)
            return
        md = getattr(self.marker, "_diag", {}) or {}
        self._marker_diag = {
            "ran": True,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "ok": bool(loc.ok), "state": str(loc.state),
            "holding": bool(getattr(loc, "holding", False)),
            "predicted": bool(getattr(loc, "predicted", False)),
            "degraded": bool(getattr(loc, "degraded", False)),
            "ids": [int(v) for v in (loc.ids or ())],
            "det_ids": [int(v) for v in (md.get("det_ids") or ())],
            "tip": ([round(float(v), 1) for v in loc.tip_px]
                    if loc.tip_px is not None else None),
            "lost_frames": int(getattr(loc, "lost_frames", 0) or 0),
            "reason": str(loc.reason or "")[:100],
            "roi": bool(md.get("roi")), "full": bool(md.get("full")),
            "zoom": bool(md.get("zoom")),
            "fallback": bool(md.get("fallback")),
            "scale": md.get("scale"),
            "box": getattr(self.marker, "_track_box", None) is not None,
            "box_px": md.get("box_px"),
            "edge": round(float(getattr(self.marker, "_last_edge", 0.0)
                                or 0.0), 1),
            "full_ms": md.get("full_ms"),
            "refine_ms": md.get("refine_ms"),
            "refine_n": md.get("refine_n"),
            "tracks": len(getattr(self.marker, "_tracks", {}) or {}),
        }
        self._marker_loc = loc
        # 吸尘只是“消费方”之一；电批/未来工步直接读 _marker_loc / _marker_tip_rect。
        consumes = "dust_coverage" in set(
            getattr(self.marker, "apply_to", set()) or {"dust_coverage"})
        if not loc.ok or loc.tip_px is None:
            if consumes and self.vacuum is not None:
                self.vacuum.set_marker(None, state=loc.state, rms=loc.rms_px,
                                       ids=loc.ids, reason=loc.reason)
            return
        M = self.roi.H_board @ np.asarray(frame_to_ref, np.float64)
        pt = cv2.perspectiveTransform(
            np.float32([[[loc.tip_px[0], loc.tip_px[1]]]]), M).reshape(-1, 2)[0]
        tip = (float(pt[0]), float(pt[1]))
        axis = None
        if loc.axis_px is not None:
            pts = np.float32([[[loc.tip_px[0], loc.tip_px[1]]],
                              [[loc.tip_px[0] + loc.axis_px[0] * 60.0,
                                loc.tip_px[1] + loc.axis_px[1] * 60.0]]])
            mapped = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
            v = mapped[1] - mapped[0]
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                axis = (float(v[0] / n), float(v[1] / n))
        self._marker_tip_rect = tip
        self._marker_axis_rect = axis
        if consumes and self.vacuum is not None:
            self.vacuum.set_marker(tip, conf=loc.conf, state=loc.state,
                                   rms=loc.rms_px, ids=loc.ids, axis=axis,
                                   holding=loc.holding)

    # ------------------------------------------------------------ 单帧处理
    def process(self, frame: np.ndarray, frame_to_ref: np.ndarray, t: float):
        rect_bgr = self.roi.to_rectified(frame, frame_to_ref)
        hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)

        if self.seq is not None:
            return self._process_plan(frame, rect_bgr, hsv, gray, t)

        if self.marker is not None:
            self._update_marker(frame, frame_to_ref,
                                {"dust_coverage"} if self._vac_active else set())

        # 角位直接从当前帧取 4 个小块（单独透视采样），既不经过主板裁剪，
        # 也不为 4 个小框去整幅稳像，避免每帧多花 ~10ms。
        if hasattr(self.corners, "update_frame"):
            corner_states = self.corners.update_frame(
                frame, self.tracker.ref_to_frame_matrix(),
                warmup=self._warmup < self.cfg.warmup_frames, t=t)
        elif getattr(self.corners, "use_ref_view", False):
            ref_bgr = self.tracker.warp_to_reference(frame)
            ref_hsv = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
            corner_states = self.corners.update(
                ref_bgr, warmup=self._warmup < self.cfg.warmup_frames, hsv=ref_hsv,
                t=t)
        else:
            corner_states = self.corners.update(
                rect_bgr, warmup=self._warmup < self.cfg.warmup_frames, hsv=hsv,
                t=t)
        edge_states = self.edges.update(rect_bgr, hsv=hsv, gray=gray)

        # 工序解锁：前序工序完成后才评估焊环画线，并在解锁瞬间清空统计，
        # 避免把解锁前（例如撕膜、擦拭）的干扰计入画笔判定。
        if not self._weld_unlocked:
            self._weld_keep_ref(rect_bgr)
            corners_done = sum(1 for c in corner_states if getattr(c, "done", c.changed)) >= 2
            edges_done = all(e.done for e in edge_states)
            timeout = self._frames_seen >= int(self.cfg.weld_unlock_fallback_s * self.fps)
            if self._warmup >= self.cfg.warmup_frames and (corners_done or edges_done or timeout):
                self._weld_unlocked = True
                self._weld_unlock_t = t
                # 用解锁前最近的干净帧重建基线：0s 时工件未就位，早期自建
                # 基线是拖影图，之后所有差分都失效；这里换成“无墨参考”。
                if not self._weld_rebuild_ref():
                    self.weld.reset_evidence()
        self._frames_seen += 1
        ring_states = self.weld.update(rect_bgr, t=t, gray=gray, hsv=hsv,
                                       active=self._weld_unlocked)

        # 吸尘必须等焊环工序真正完成后再计，避免把画线剩下的笔画/手算成吸尘
        if not self._vac_active and self.weld.done:
            self._vac_active = True
            self.vacuum.reset_counts()
        vac_ref = vac_ref_hsv = vac_ref_gray = None
        ring_mode = bool(getattr(self.vacuum, "ring_mode", 0))
        if self._vac_active and (not ring_mode or
                                 bool(getattr(self.vacuum, "needs_ref", False))):
            vac_ref = self.tracker.warp_to_reference(frame)
            vac_ref_hsv = cv2.cvtColor(vac_ref, cv2.COLOR_BGR2HSV)
            vac_ref_gray = cv2.cvtColor(vac_ref, cv2.COLOR_BGR2GRAY)
        vac_cov = self.vacuum.update(rect_bgr, t=t, gray=gray, hsv=hsv,
                                     active=self._vac_active,
                                     ref_bgr=vac_ref, ref_hsv=vac_ref_hsv,
                                     ref_gray=vac_ref_gray,
                                     ref_scale=self.tracker.scale)
        if self._warmup < self.cfg.warmup_frames:
            self._warmup += 1

        state = self.fsm.update(t, corners=corner_states, edges=edge_states,
                                weld=self.weld, vacuum=self.vacuum)
        return rect_bgr, corner_states, edge_states, ring_states, state, vac_cov

    # ------------------------------------------------------ 计划驱动单帧
    def _process_plan(self, frame, rect_bgr, hsv, gray, t: float,
                      active_steps: set | None = None,
                      return_signals: bool = False):
        self._frames_seen += 1
        if not self.evidence_enabled:
            active = set()          # 到位前只做影子评估，不计完成证据
        elif active_steps is not None:
            active = {p.detector for p in self.plan
                      if p.id in active_steps and p.id in self.assigned_steps}
        else:
            active = self.seq.active_detectors() if self.seq is not None else set()
        # 本视角没分配的检测器不跑；影子评估只保留本视角真正会用到的类型。
        active &= self.detector_whitelist
        if "weld_mark" not in active and "weld_mark" in self.detector_whitelist:
            self._weld_keep_ref(rect_bgr)
        # 解锁瞬间清证据：基线/背景保留，只清完成计数，避免把解锁前的动作算进来
        if "corner_shim" in active and "corner_shim" not in self._active_prev:
            self.corners.reset_evidence()
        if "edge_sweep" in active and "edge_sweep" not in self._active_prev:
            self.edges.reset_counts()
        if "edge_sticker" in active and "edge_sticker" not in self._active_prev:
            self.sticker.reset_evidence()
        if "edge_checkpoint" in active and "edge_checkpoint" not in self._active_prev:
            self.edge_ck.reset_counts()
            if self.hand_target is not None:
                self.hand_target.reset()
        if "weld_mark" in active and "weld_mark" not in self._active_prev:
            # 用解锁前最近的干净帧重建焊环基线（见 _weld_keep_ref）
            if not self._weld_rebuild_ref():
                self.weld.reset_evidence()
        if "dust_coverage" in active and "dust_coverage" not in self._active_prev:
            self.vacuum.reset_counts()
        self._active_prev = set(active)

        corner_active = "corner_shim" in active
        if "corner_shim" not in self.detector_whitelist:
            corner_states = []
        elif hasattr(self.corners, "update_frame"):
            corner_states = self.corners.update_frame(
                frame, self.tracker.ref_to_frame_matrix(),
                warmup=self._warmup < self.cfg.warmup_frames, active=corner_active,
                t=t)
        elif getattr(self.corners, "use_ref_view", False):
            ref_bgr = self.tracker.warp_to_reference(frame)
            ref_hsv = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
            corner_states = self.corners.update(
                ref_bgr, warmup=self._warmup < self.cfg.warmup_frames,
                hsv=ref_hsv, active=corner_active, t=t)
        else:
            corner_states = self.corners.update(
                rect_bgr, warmup=self._warmup < self.cfg.warmup_frames,
                hsv=hsv, active=corner_active, t=t)

        if "edge_sweep" in self.detector_whitelist:
            edge_states = self.edges.update(
                rect_bgr, hsv=hsv, gray=gray, active="edge_sweep" in active)
        else:
            edge_states = []
        # 贴纸残留：绝对判据。未解锁时也做观测（HUD 能看到贴纸框），但不累计“已撕”证据。
        if "edge_sticker" in self.detector_whitelist:
            self.sticker.update(rect_bgr, hsv=hsv, gray=gray,
                                active="edge_sticker" in active)
        # 塑料尺/手沿长边关卡：手在稳像参考视图里定位，再映射到长边带的
        # 参考视图几何上；和 Studio 的 checkpoint 积木同一套坐标。
        # 吸尘吸头同理：立体物必须在参考视图里定位，再映射回矫正图。
        need_ref = ("edge_checkpoint" in active and self.hand_target is not None
                    and not self.mono
                    and "edge_checkpoint" in self.detector_whitelist)
        if ("dust_coverage" in active
                and "dust_coverage" in self.detector_whitelist
                and bool(getattr(self.vacuum, "needs_ref", False))):
            need_ref = True
        ref_bgr = ref_hsv = ref_gray = None
        if need_ref:
            ref_bgr = self.tracker.warp_to_reference(frame)
            ref_hsv = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
            ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        hands = []
        if ("edge_checkpoint" in active and self.hand_target is not None
                and not self.mono and "edge_checkpoint" in self.detector_whitelist):
            hands = self.hand_target.update(ref_bgr, ref_hsv, ref_gray, t)
        if "edge_checkpoint" in self.detector_whitelist:
            self.edge_ck.update(rect_bgr, hands, self.tracker.scale, gray=gray,
                                active="edge_checkpoint" in active)
        if "weld_mark" in self.detector_whitelist:
            ring_states = self.weld.update(
                rect_bgr, t=t, gray=gray, hsv=hsv, active="weld_mark" in active)
        else:
            ring_states = []
        if self.marker is not None:
            self._update_marker(frame, self.tracker.frame_to_ref_matrix(),
                                active)
        if "dust_coverage" in self.detector_whitelist:
            vac_cov = self.vacuum.update(
                rect_bgr, t=t, gray=gray, hsv=hsv, active="dust_coverage" in active,
                ref_bgr=ref_bgr, ref_hsv=ref_hsv, ref_gray=ref_gray,
                ref_scale=self.tracker.scale)
        else:
            vac_cov = 0.0
        if self._warmup < self.cfg.warmup_frames:
            self._warmup += 1

        signals = self._build_signals(corner_states, edge_states, ring_states,
                                      vac_cov, only_steps=self.assigned_steps,
                                      t=t)
        items = self._build_items(corner_states, edge_states, ring_states)
        for sid, sig in signals.items():
            sig["items"] = items.get(sid, {})
        global_local = (not self.multi_view and active_steps is None
                        and not return_signals)
        if not self.evidence_enabled:
            # 不推进 FSM：门控/超时/cycle_time 都从“记录真正建立”时开始
            state = self.seq.peek(t) if self.seq is not None else None
        elif global_local:
            state = self.seq.update(t, signals)
            self._vac_active = any(
                st.detector == "dust_coverage" and st.status in ("ing", "ok", "ng")
                for st in state.steps.values())
        else:
            state = self.seq.snapshot() if self.seq is not None else None
            if any(p.detector == "dust_coverage" and p.id in (active_steps or set())
                   for p in self.plan):
                self._vac_active = True
        if return_signals:
            return (rect_bgr, corner_states, edge_states, ring_states, state,
                    vac_cov, signals, items)
        return rect_bgr, corner_states, edge_states, ring_states, state, vac_cov

    def process_view(self, frame: np.ndarray, t: float,
                     active_steps: set | None = None) -> ViewProcessResult:
        """多视角模式：只返回本视角的信号/item，不推进本地 FSM。"""
        m = self.tracker.frame_to_ref_matrix()
        rect_bgr = self.roi.to_rectified(frame, m)
        hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
        rect_bgr, cst, est, rst, state, vac_cov, signals, items = \
            self._process_plan(frame, rect_bgr, hsv, gray, t,
                               active_steps=active_steps, return_signals=True)
        return ViewProcessResult(
            view_id=self.view_id, rect=rect_bgr, corners=cst, edges=est,
            rings=rst, state=state, vac_cov=float(vac_cov),
            signals=signals, active_steps=set(active_steps or ()),
            t=float(t))

    def _build_items(self, corner_states, edge_states, ring_states) -> dict:
        """把各检测器状态归一化成 item；供多视角 items_* 融合。"""
        out: dict = {}
        for p in self.plan:
            if p.id not in self.assigned_steps:
                continue
            refs = list(getattr(p, "roi_refs", ()) or ())
            group = str(refs[0]) if refs else ""
            det = str(p.detector)
            if det == "corner_shim":
                out[p.id] = items_from_corner_states(corner_states,
                                                     group or "corners")
            elif det == "edge_sweep":
                out[p.id] = items_from_edge_states(edge_states,
                                                   group or "long_edges")
            elif det == "edge_sticker":
                out[p.id] = items_from_sticker_states(
                    getattr(self.sticker, "states", []),
                    group or "long_sticker")
            elif det == "edge_checkpoint":
                out[p.id] = items_from_checkpoint_states(
                    getattr(self.edge_ck, "states", []),
                    group or "long_edges")
            elif det == "weld_mark":
                out[p.id] = items_from_ring_states(ring_states,
                                                   group or "weld_rings")
            elif det == "dust_coverage":
                out[p.id] = self._dust_items(group)
            else:
                out[p.id] = {}
        return out

    def _dust_items(self, group: str) -> dict:
        """吸尘 ring/zone 的 item 视图；legacy 热图没有稳定 item。"""
        vac = self.vacuum
        try:
            if bool(getattr(vac, "ring_mode", 0)):
                raw = vac.ring_items() if hasattr(vac, "ring_items") else []
                return items_from_dust_items(raw, group or "weld_rings",
                                             zone=False)
            if bool(getattr(vac, "zone_mode", 0)):
                raw = vac.zone_items() if hasattr(vac, "zone_items") else []
                return items_from_dust_items(raw, group or "vacuum_surface",
                                             zone=True)
        except Exception:
            return {}
        return {}

    def _build_signals(self, corner_states, edge_states, ring_states,
                       vac_cov: float, only_steps=None,
                       t: float = 0.0) -> dict[str, dict]:
        """把检测器输出归一化成每个工步的 progress/done/detail。"""
        out: dict[str, dict] = {}
        steps = [p for p in self.plan
                 if not only_steps or p.id in only_steps]
        for p in steps:
            if p.detector == "marker_tip":
                loc = self._marker_loc
                usable = bool(loc is not None and loc.ok
                              and loc.tip_px is not None)
                predicted = bool(getattr(loc, "predicted", False))
                degraded = bool(getattr(loc, "degraded", False))
                params = p.params or {}
                if usable and int(params.get("require_stable", 0) or 0):
                    usable = bool(getattr(loc, "stable", False))
                hold_s = max(0.0, float(params.get("hold_s", 0.3) or 0.0))
                if usable:
                    since = self._marker_step_since.get(p.id)
                    if since is None:
                        since = float(t)
                        self._marker_step_since[p.id] = since
                    elapsed = max(0.0, float(t) - since)
                else:
                    self._marker_step_since.pop(p.id, None)
                    elapsed = 0.0
                progress = (1.0 if hold_s <= 0.0
                            else min(1.0, elapsed / hold_s))
                if str(p.complete.mode) in ("threshold", "coverage", "ratio"):
                    need = max(1e-6, float(p.complete.need))
                else:
                    need = 1.0
                # 短时预测/单码降级帧只保持显示/重捕连续，不单独把定位工步
                # 判完成；至少要有真实多码检出帧落在驻留窗口内。
                done = bool(usable and progress >= need
                            and not predicted and not degraded)
                if usable:
                    tx, ty = (float(loc.tip_px[0]), float(loc.tip_px[1]))
                    detail = f"批头 ({tx:.0f},{ty:.0f}) px · {loc.state}"
                    if loc.ids:
                        detail += " · 码 " + ",".join(
                            str(v) for v in loc.ids)
                    if predicted:
                        detail += " · 预测"
                    elif degraded:
                        detail += " · 单码"
                    elif getattr(loc, "stable", False):
                        detail += " · 稳定"
                    elif hold_s > 0 and not done:
                        detail += f" · {elapsed:.1f}/{hold_s:g}s"
                else:
                    reason = ""
                    if loc is not None and not loc.ok:
                        reason = str(loc.reason or "")
                    detail = ("未识别到批头" + (f" · {reason}" if reason else ""))
                out[p.id] = {"progress": progress, "done": done,
                             "detail": detail}
                continue
            if p.detector == "corner_shim":
                total = max(1, len(corner_states))
                done_n = sum(1 for c in corner_states if getattr(c, "done", c.changed))
                if str(p.complete.mode) == "count_changed":
                    need = max(1, int(round(float(p.complete.need))))
                else:
                    need = total
                progress = done_n / total
                done = done_n >= need
                if str(p.complete.mode) == "threshold":
                    done = progress >= float(p.complete.need)
                out[p.id] = {
                    "progress": progress,
                    "done": done,
                    "detail": f"{done_n}/{total} 角已完成拆装（判定 ≥{need}）",
                }
            elif p.detector == "edge_sweep":
                cov = [float(getattr(e, "coverage", 0.0)) for e in edge_states]
                progress = sum(cov) / max(1, len(cov)) if cov else 0.0
                done = bool(edge_states) and all(e.done for e in edge_states)
                if str(p.complete.mode) == "threshold":
                    done = progress >= float(p.complete.need)
                out[p.id] = {
                    "progress": progress,
                    "done": done,
                    "detail": " ".join(
                        f"{e.name}:{'OK' if e.done else f'{e.coverage * 100:.0f}%'}"
                        for e in edge_states),
                }
            elif p.detector == "edge_sticker":
                ss = self.sticker.states
                done_n = sum(1 for s in ss if s.done)
                total = max(1, len(ss))
                progress = done_n / total
                if str(p.complete.mode) in ("ratio", "threshold", "coverage"):
                    done = progress >= float(p.complete.need)
                else:
                    done = bool(ss) and done_n >= total
                detail = " ".join(
                    (f"{s.name}:已撕好" if s.done else
                     (f"{s.name}:{s.count} 处" if s.count else f"{s.name}:遮挡" if s.occluded
                      else f"{s.name}:0 处"))
                    for s in ss)
                if not done:
                    # 还数得到贴纸时明说是“待撕”，避免和“正在确认”混在一起
                    if any(s.count for s in ss):
                        detail += " · 待撕"
                    else:
                        detail += " · 确认中"
                out[p.id] = {"progress": progress, "done": done, "detail": detail}
            elif p.detector == "edge_checkpoint":
                ck = self.edge_ck.states
                vals = [float(getattr(s, "progress", 0.0)) for s in ck]
                progress = sum(vals) / max(1, len(vals)) if vals else 0.0
                if str(p.complete.mode) in ("ratio", "threshold"):
                    done = progress >= float(p.complete.need)
                else:
                    done = bool(ck) and all(s.done for s in ck)
                out[p.id] = {
                    "progress": progress,
                    "done": done,
                    "detail": " ".join(
                        f"{s.name}:{'OK' if s.done else f'{s.progress * 100:.0f}%'}"
                        for s in ck),
                }
            elif p.detector == "weld_mark":
                ratio = float(self.weld.ratio)
                if str(p.complete.mode) == "ratio":
                    done = ratio >= float(p.complete.need)
                else:
                    done = bool(self.weld.done)
                if str(p.complete.mode) == "threshold":
                    done = ratio >= float(p.complete.need)
                detail = (f"{self.weld.marked_count}/{len(self.weld.states)} 个焊环已画线 "
                          f"({'/'.join(str(v) for v in self.weld.row_counts)} 每行)")
                wait = getattr(self.weld, "waiting_ring", "")
                back = list(getattr(self.weld, "backfill_names", []) or [])
                if wait:
                    detail += f" · 等待 {wait}"
                preink = int(getattr(self.weld, "preink_count", 0))
                if preink:
                    detail += f" · 预画 {preink}"
                if back:
                    detail += f" · 待补做 {'/'.join(back[:3])}"
                out[p.id] = {
                    "progress": ratio,
                    "done": done,
                    "detail": detail,
                }
            elif p.detector == "dust_coverage":
                cov = float(vac_cov)
                if bool(getattr(self.vacuum, "ring_mode", 0)):
                    done = bool(self.vacuum.done)
                    progress = float(self.vacuum.progress)
                    detail = (f"吸尘 {self.vacuum.passed_count}/"
                              f"{self.vacuum.valid_count} 环")
                    rows = list(getattr(self.vacuum, "ring_row_counts", []) or [])
                    if rows:
                        detail += f" ({'/'.join(str(v) for v in rows)} 每行)"
                    missed = list(self.vacuum.missed_zones)[:8]
                    if missed:
                        detail += " · 缺 " + " ".join(n for n, _ in missed)
                elif bool(getattr(self.vacuum, "zone_mode", 0)):
                    done = bool(self.vacuum.done)
                    progress = float(self.vacuum.progress)
                    detail = (f"分区 {self.vacuum.passed_count}/"
                              f"{self.vacuum.valid_count} · 覆盖 {cov * 100:.0f}%")
                    missed = list(getattr(self.vacuum, "missed_zones", []))[:4]
                    if missed:
                        detail += " · 缺 " + " ".join(
                            f"{name}{ratio * 100:.0f}%" for name, ratio in missed)
                else:
                    if str(p.complete.mode) in ("coverage", "threshold"):
                        done = cov >= float(p.complete.need)
                    else:
                        done = bool(self.vacuum.done)
                    progress = min(1.0, cov)
                    detail = f"热力覆盖率 {cov * 100:.0f}%"
                out[p.id] = {
                    "progress": progress,
                    "done": done,
                    "detail": detail,
                }
        return out

    def render(self, frame: np.ndarray, rect_bgr: np.ndarray, corner_states, edge_states,
               ring_states, state: ProcessState, fps: float, extra: str = "",
               *, copy: bool = True) -> np.ndarray:
        # 画面叠加默认返回新数组；实时链路确认没有“原始帧”下游消费者时
        # 可传 copy=False 直接在当帧画布上绘制，省掉 2448x2048 约 7ms 的复制。
        if (copy or not getattr(frame, "flags", None)
                or not frame.flags.writeable
                or not frame.flags.c_contiguous):
            out = frame.copy()
        else:
            out = frame
        if self.marker is not None and self._marker_loc is not None:
            try:
                self.marker.draw(out, self._marker_loc)
            except Exception:                         # noqa: BLE001
                pass
            loc = self._marker_loc
            extra = (f"{extra}  MKR {loc.state} {loc.rms_px:.2f}px").strip()
        heat = None
        if self._vac_active and self.show_heat:   # 未进入吸尘工序/关掉热力图时不生成，省 ~7 ms/帧
            heat = self.vacuum.heat_overlay(self.roi.rect_size)
        self.hud.draw_overlay(out, self.tracker, ring_states, edge_states, corner_states,
                              state, heat_rgba=heat, rect_bgr=rect_bgr,
                              sticker_states=self.sticker.states)
        # 调试：把“作用点”画成十字 + 半径圆，肉眼确认热区是否贴着吸嘴
        if self._vac_active and self.show_heat and self.vacuum.tip is not None:
            tx, ty = self.vacuum.tip
            ref = cv2.perspectiveTransform(
                np.float32([[[tx, ty]]]), self.roi.H_board_inv).reshape(-1, 2)
            p = self.tracker.ref_points_to_frame(ref)[0]
            ref2 = cv2.perspectiveTransform(
                np.float32([[[tx + self.vacuum.radius_px, ty]]]),
                self.roi.H_board_inv).reshape(-1, 2)
            p2 = self.tracker.ref_points_to_frame(ref2)[0]
            cx, cy = int(round(p[0])), int(round(p[1]))
            r = max(6, int(round(np.hypot(p2[0] - p[0], p2[1] - p[1]))))
            cv2.drawMarker(out, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 28, 2)
            cv2.circle(out, (cx, cy), r, (0, 255, 255), 2, cv2.LINE_AA)
        # 吸尘头强定位（shadow）：绿色十字；不参与吸尘判定
        head_tip = getattr(self.vacuum, "head_tip_rect", None)
        if self._vac_active and self.show_heat and head_tip is not None:
            ref = cv2.perspectiveTransform(
                np.float32([[[head_tip[0], head_tip[1]]]]),
                self.roi.H_board_inv).reshape(-1, 2)
            hp = self.tracker.ref_points_to_frame(ref)[0]
            hx, hy = int(round(hp[0])), int(round(hp[1]))
            cv2.drawMarker(out, (hx, hy), (0, 255, 0),
                           cv2.MARKER_CROSS, 24, 2)
            cv2.circle(out, (hx, hy), 7, (0, 255, 0), 2, cv2.LINE_AA)
            h_stage = str(getattr(self.vacuum, "head_stage", ""))
            h_conf = float(getattr(self.vacuum, "head_conf", 0.0))
            cv2.putText(out, f"HEAD {h_stage} {h_conf:.2f}",
                        (hx + 10, max(18, hy - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                        cv2.LINE_AA)
        if state is not None:
            self.hud.draw_panel(out, state, self.tracker, ring_states, fps=fps,
                                extra=extra)
        self.hud.draw_legend(out)
        return out

    # ---------------------------------------------------------------- 主循环
    def run(self, output: str | None = None, show: bool = None,
            progress_every: int = 200) -> dict:
        cfg = self.cfg
        show = cfg.show if show is None else show
        f0, f1 = self._frame_range()
        print(f"视频 {cfg.video}  {self.size[0]}x{self.size[1]} @ {self.fps:.2f}fps  "
              f"帧 {f0}~{f1 - 1}" + ("  [黑白识别]" if self.mono else ""))
        print(self.roi.info())
        print("预计算运动跟踪…")
        tracks = self.build_tracks()

        writer = None
        results = {"frames": 0, "signals": [], "elapsed": 0.0}
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        t_start = time.perf_counter()
        processed = 0
        state = None

        for idx in range(f0, f1):
            ok, frame = self.cap.read()
            if not ok:
                break
            if (idx - f0) % cfg.stride:
                if idx in tracks:
                    del tracks[idx]
                continue
            m = tracks.pop(idx, None)
            if m is None:
                continue
            t = idx / self.fps
            rect_bgr, cst, est, rst, state, vac_cov = self.process(frame, m, t)
            processed += 1
            elapsed = time.perf_counter() - t_start
            fps_now = processed / elapsed if elapsed > 0 else 0.0
            extra = f"p75/帧 {elapsed / max(1, processed) * 1000:.1f}ms"
            if self.mono:
                extra += " · 黑白"
            if cfg.view == "stable":
                canvas = rect_bgr.copy()
            else:
                canvas = self.render(frame, rect_bgr, cst, est, rst, state, fps_now, extra)
            if output:
                to_write = canvas
                if abs(cfg.out_scale - 1.0) > 1e-6:
                    to_write = cv2.resize(canvas, None, fx=cfg.out_scale, fy=cfg.out_scale,
                                          interpolation=cv2.INTER_AREA)
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    h, w = to_write.shape[:2]
                    writer = cv2.VideoWriter(output, fourcc, self.fps / cfg.stride, (w, h))
                writer.write(to_write)
            if show:
                cv2.imshow("SCOPE", canvas)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            head_res = getattr(self.vacuum, "head_result", None)
            head_tip = getattr(self.vacuum, "head_tip_rect", None)
            if head_res is None:
                head_state = ""
            elif head_res.locked:
                head_state = "locked"
            elif head_res.best is not None:
                head_state = "candidate"
            else:
                head_state = "lost"
            results["signals"].append(FrameSignals(
                t=t, marked=self.weld.marked_count, rings=len(self.weld.states),
                edge_cov=[e.coverage for e in est],
                corner_ok=sum(1 for c in cst if getattr(c, "done", c.changed)),
                vacuum_cov=vac_cov, fg_ratio=self.vacuum.last_fg_ratio,
                vac_active=int(self._vac_active),
                head_tip=tuple(head_tip) if head_tip is not None else None,
                head_state=head_state,
                head_conf=float(getattr(self.vacuum, "head_conf", 0.0)),
                head_stage=str(getattr(self.vacuum, "head_stage", "")),
                marker_state=(self._marker_loc.state
                              if self._marker_loc is not None else ""),
                marker_rms=(self._marker_loc.rms_px
                            if self._marker_loc is not None else 0.0),
                marker_ids=tuple(self._marker_loc.ids
                                 if self._marker_loc is not None else ()),
                marker_tip=self._marker_tip_rect,
                marker_stable=(bool(self._marker_loc.stable)
                               if self._marker_loc is not None else False),
                marker_corner_window=(bool(self._marker_loc.corner_window)
                                      if self._marker_loc is not None
                                      else False),
                marker_dwell_s=(float(self._marker_loc.tip_dwell_s)
                                if self._marker_loc is not None else 0.0),
                marker_tip_stable=(bool(self._marker_loc.tip_stable)
                                   if self._marker_loc is not None
                                   else False),
                marker_tip_dev=(float(self._marker_loc.tip_dev_mm)
                                if self._marker_loc is not None else 0.0)))
            if progress_every and processed % progress_every == 0:
                print(f"  [{idx}/{f1}] t={t:6.1f}s 焊环 {self.weld.marked_count}/{len(self.weld.states)} "
                      f"长边 {[f'{e.coverage * 100:.0f}%' for e in est]} 吸尘 {vac_cov * 100:.0f}% "
                      f"({fps_now:.1f} FPS)")

        results["frames"] = processed
        results["elapsed"] = time.perf_counter() - t_start
        results["final_state"] = state
        results["weld"] = self.weld
        results["vacuum"] = self.vacuum
        if state is None:
            # 区间内没有一帧可用（常见于区间不含参考帧又加了 --no-extra-track）：
            # 明确告知原因，而不是抛 UnboundLocalError
            print(f"警告：帧区间 [{f0}, {f1}) 内没有可处理的帧。"
                  f"ROI 定义在参考帧（第 {self.ref_frame_index} 帧），"
                  f"请让区间覆盖参考帧，或去掉 --no-extra-track 以便反向跟踪补齐。")
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        if cfg.log_csv:
            self._write_csv(cfg.log_csv, results["signals"])
        print(f"处理完成：{processed} 帧，耗时 {results['elapsed']:.1f}s "
              f"({processed / max(1e-6, results['elapsed']):.1f} FPS)")
        return results

    @staticmethod
    def _write_csv(path: str, signals: list[FrameSignals]) -> None:
        import csv
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t", "marked", "rings", "edge0_cov", "edge1_cov", "corners_ok",
                        "vacuum_cov", "fg_ratio", "vac_active",
                        "head_x", "head_y", "head_state", "head_conf",
                        "head_stage",
                        "marker_state", "marker_rms", "marker_ids",
                        "marker_x", "marker_y", "marker_stable",
                        "marker_corner_window",
                        "marker_dwell_s", "marker_tip_stable", "marker_tip_dev"])
            for s in signals:
                ht = s.head_tip
                mt = s.marker_tip
                w.writerow([f"{s.t:.3f}", s.marked, s.rings,
                            f"{s.edge_cov[0]:.4f}" if s.edge_cov else "",
                            f"{s.edge_cov[1]:.4f}" if len(s.edge_cov) > 1 else "",
                            s.corner_ok, f"{s.vacuum_cov:.4f}", f"{s.fg_ratio:.4f}",
                            s.vac_active,
                            f"{ht[0]:.1f}" if ht else "",
                            f"{ht[1]:.1f}" if ht else "",
                            s.head_state, f"{s.head_conf:.3f}", s.head_stage,
                            s.marker_state, f"{s.marker_rms:.3f}",
                            ";".join(str(v) for v in (s.marker_ids or ())),
                            f"{mt[0]:.1f}" if mt else "",
                            f"{mt[1]:.1f}" if mt else "",
                            int(bool(s.marker_stable)),
                            int(bool(s.marker_corner_window)),
                            f"{s.marker_dwell_s:.3f}",
                            int(bool(s.marker_tip_stable)),
                            f"{s.marker_tip_dev:.3f}"])
        print(f"信号日志写入 {path}")

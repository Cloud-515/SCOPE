"""配置页的试跑线程：后台跑 ``StudioRuntime``，只把最新一帧交给界面。

设计跟主监控页的 ``DetectEngine`` 一致：容量为 1 的最新帧槽，界面按自己的
节奏取；界面慢不会拖慢试跑。配置页拖动框时会把线程暂停，避免边拖边换帧
导致坐标映射跳变。
"""
from __future__ import annotations

import queue
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from scope.studio_core import StudioConfig, StudioRuntime

from .engine import EnginePipeline


class LatestFrame:
    """容量为 1 的最新结果槽。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data = None

    def put(self, data) -> None:
        with self._lock:
            self._data = data

    def take(self):
        with self._lock:
            data, self._data = self._data, None
            return data


class StudioRunWorker(QThread):
    """后台试跑：``StudioRuntime`` + 叠加渲染。"""

    failed = Signal(str)
    finishedRun = Signal()
    ready = Signal(dict)

    def __init__(self, cfg: StudioConfig, video_path: str | None = None,
                 runtime: StudioRuntime | None = None, parent=None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.video_path = video_path
        self._runtime = runtime      # 在主线程预建，避免在 QThread 里首次 import 触发 shiboken 钩子卡住
        self.slot = LatestFrame()
        self.paused = False
        self.rect_view = False
        self.frames = 0
        self._stop = False
        self._skip_id = None
        self._skip_lock = threading.Lock()
        self._commands: queue.Queue = queue.Queue()
        self._last = None

    # ------------------------------------------------------------ 外部控制
    def set_skip(self, region_id) -> None:
        with self._skip_lock:
            self._skip_id = region_id
        self.request_refresh()

    def request_refresh(self) -> None:
        self._commands.put(("refresh", None))

    def reset_group(self, gid: str) -> None:
        self._commands.put(("reset", gid))

    def rebuild(self) -> None:
        self._commands.put(("rebuild", None))

    def stop(self) -> None:
        self._stop = True

    # ------------------------------------------------------------ 主循环
    def run(self) -> None:                       # noqa: C901
        if self._runtime is not None:
            rt = self._runtime
        else:
            try:
                rt = StudioRuntime(self.cfg, video_path=self.video_path)
            except BaseException as exc:         # 视频打不开 / SystemExit
                self.failed.emit(f"试跑启动失败：{exc}")
                return
        self.ready.emit({"fps": rt.fps, "plane": rt.plane_source})
        try:
            while not self._stop:
                self._drain(rt)
                if self.paused:
                    self.msleep(25)
                    continue
                ok, frame = rt.cap.read()
                if not ok:
                    break
                t = rt.cap.get(cv2.CAP_PROP_POS_FRAMES) / max(1.0, rt.fps)
                try:
                    states = rt.process(frame, t, force_targets=True)
                    self._last = (frame.copy(), states, t)
                    self._render(rt, frame, states, t)
                    self.frames += 1
                except Exception as exc:             # noqa: BLE001
                    self.failed.emit(f"试跑出错：{exc}")
                    break
                self.msleep(1)
        finally:
            try:
                rt.cap.release()
            except Exception:
                pass
            self.finishedRun.emit()

    def _drain(self, rt: StudioRuntime) -> None:
        while True:
            try:
                cmd, arg = self._commands.get_nowait()
            except queue.Empty:
                break
            try:
                if cmd == "reset":
                    rt.reset_group(arg)
                elif cmd == "rebuild":
                    rt.rebuild_blocks()
                elif cmd == "refresh" and self._last is not None and self.paused:
                    # 只有暂停时才重画最后一帧；运行中下一帧自然会用新设置，避免画面回退
                    frame, states, t = self._last
                    self._render(rt, frame, states, t)
            except Exception:                        # 单条命令失败不影响试跑
                continue

    def _skip(self):
        with self._skip_lock:
            return self._skip_id

    def _render(self, rt: StudioRuntime, frame, states, t: float) -> None:
        rect_view = bool(self.rect_view) and rt.roi is not None
        if rect_view:
            view_frame = rt.prepare(frame)
            ov = rt.rect_points()
            targets = rt.target_positions
            tscale = 1.0
            title = "配置台试跑（工件平面矫正视图）"
        else:
            view_frame = frame.copy()
            ov = rt.display_points()
            targets = rt.target_positions_ref
            tscale = 1.0 / max(1e-6, rt.scale)
            title = "配置台试跑"
        only = rt.display_groups()
        cur = rt.current_step()
        lines = [f"t={t:5.1f}s  当前工步: {cur.name if cur else '全部完成'}",
                 f"平面: {rt.plane_source}",
                 "目标定位: " + (", ".join(
                     f"{tid}={len(v)}" for tid, v in rt.target_positions_ref.items()) or "无")] + [
                 f"[{'OK' if s['ok'] else ('>>' if s['active'] else '--')}] "
                 f"{s['step'].name}  {s['n_ok']}/{s['n']}" for s in rt.step_status()]
        skip = {self._skip()} if self._skip() else None
        img = rt.cfg.render_overlay(view_frame.copy(), states, points_override=ov,
                                    only_groups=only, scale=1.0,
                                    panel_state={"title": title, "lines": lines},
                                    skip_regions=skip)
        rt.cfg.draw_gates(img, rt.blocks, points_override=ov, only_groups=only,
                          skip_regions=skip)
        rt.cfg.draw_targets(img, targets, scale=tscale,
                            infos={tid: tp.last_info for tid, tp in rt.targets.items()})
        self.slot.put({
            "bgr": img,
            "mode": "rect" if rect_view else "raw",
            "tracker_M": np.array(rt.tracker.matrix, dtype=np.float64).copy(),
            "tracker_scale": rt.scale,
            "H_board": (np.array(rt.roi.H_board, dtype=np.float64).copy()
                        if rt.roi is not None else None),
            "states": states,
            "only": only,
            "t": t,
        })


class ProductionRunWorker(QThread):
    """按**生产配方**试跑：直接驱动 ``EnginePipeline``（工位+配方+标定）。

    与 :class:`StudioRunWorker` 的区别：
    * 参数、工步顺序、门控、完成判据全部来自 ``config/recipes/*.json``；
    * ROI 来自主程序标定 ``config/calib/*.json``（配置台先把框同步到标定）；
    * 画面直接用主程序的 HUD（热力图、作用点十字、工步面板），不再叠配置台积木。
    """

    failed = Signal(str)
    finishedRun = Signal()
    ready = Signal(dict)

    def __init__(self, engine: EnginePipeline, parent=None) -> None:
        super().__init__(parent)
        self.eng = engine
        self.slot = LatestFrame()
        self.paused = False
        self.rect_view = False       # 兼容 StudioPage 的控件；生产模式固定原帧视图
        self.frames = 0
        self._stop = False

    # ------------------------------------------------------------ 兼容接口
    def stop(self) -> None:
        self._stop = True

    def request_refresh(self) -> None:
        pass

    def set_skip(self, region_id) -> None:
        pass

    def reset_group(self, gid: str) -> None:
        pass

    def rebuild(self) -> None:
        pass

    # ------------------------------------------------------------ 主循环
    def run(self) -> None:
        eng = self.eng
        fps = float(eng.pipe.fps or 30.0)
        idx = int(eng.start_index())
        try:
            eng.seek(idx)
            self.ready.emit({"fps": fps, "source": eng.source_desc,
                             "mode": "production"})
            t0 = time.perf_counter()
            while not self._stop:
                if self.paused:
                    self.msleep(25)
                    continue
                ok, frame = eng.read()
                if not ok:
                    break
                t = idx / fps
                try:
                    eng.track(frame)
                    det = eng.detect(frame, t)
                    self.frames += 1
                    fps_now = self.frames / max(1e-6, time.perf_counter() - t0)
                    img = eng.render(frame, det, fps_now, "生产配方")
                    self.slot.put({
                        "bgr": img,
                        "mode": "raw",
                        "tracker_M": np.array(eng.pipe.tracker.ref_to_frame_matrix(),
                                              dtype=np.float64).copy(),
                        "tracker_scale": eng.pipe.tracker.scale,
                        "H_board": np.array(eng.pipe.roi.H_board,
                                            dtype=np.float64).copy(),
                        "states": {},
                        "only": set(),
                        "t": t,
                    })
                except Exception as exc:             # noqa: BLE001
                    self.failed.emit(f"生产配方试跑出错：{exc}")
                    break
                idx += 1
                self.msleep(1)
        except BaseException as exc:                 # 视频打不开 / SystemExit
            self.failed.emit(f"生产配方试跑启动失败：{exc}")
        finally:
            try:
                eng.pipe.cap.release()
            except Exception:
                pass
            self.finishedRun.emit()

"""分件与预录：人工 / HTTP 外触发 / 空场自动识别。

引擎只负责调用这里的状态机；HTTP 服务在 App 层，避免算法核心依赖网络。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .flow import FlowConfig


@dataclass
class CycleConfig:
    mode: str = "manual"              # manual | http | auto_empty | flow
    pre_roll_s: float = 3.0
    pre_roll_fps: float = 5.0
    http_host: str = "127.0.0.1"
    http_port: int = 8765
    http_token: str = ""
    auto_next: bool = True
    empty_ref: str = ""
    empty_diff: float = 12.0
    present_frames: int = 4
    absent_frames: int = 10
    flow: FlowConfig = field(default_factory=FlowConfig)

    @classmethod
    def from_dict(cls, data: dict | None) -> "CycleConfig":
        raw = dict(data or {})

        def _float(key: str, default: float, lo: float, hi: float) -> float:
            try:
                value = float(raw.get(key, default))
            except (TypeError, ValueError):
                value = default
            return max(lo, min(hi, value))

        def _int(key: str, default: int, lo: int, hi: int) -> int:
            try:
                value = int(raw.get(key, default))
            except (TypeError, ValueError):
                value = default
            return max(lo, min(hi, value))

        mode = str(raw.get("mode", "manual") or "manual").lower()
        if mode not in ("manual", "http", "auto_empty", "flow"):
            mode = "manual"
        present_frames = _int("present_frames", 4, 1, 300)
        absent_frames = _int("absent_frames", 10, 1, 600)
        flow = FlowConfig.from_dict(raw.get("flow") or {})
        # 有件/空场去抖在 cycle 顶层，flow 复用同一组参数，避免两处配置打架
        flow.present_frames = present_frames
        flow.absent_frames = absent_frames
        return cls(
            mode=mode,
            pre_roll_s=_float("pre_roll_s", 3.0, 0.0, 30.0),
            pre_roll_fps=_float("pre_roll_fps", 5.0, 1.0, 15.0),
            http_host=str(raw.get("http_host", "127.0.0.1") or "127.0.0.1"),
            http_port=_int("http_port", 8765, 1, 65535),
            http_token=str(raw.get("http_token", "") or ""),
            auto_next=bool(raw.get("auto_next", True)),
            empty_ref=str(raw.get("empty_ref", "") or ""),
            empty_diff=_float("empty_diff", 12.0, 0.1, 255.0),
            present_frames=present_frames,
            absent_frames=absent_frames,
            flow=flow,
        )


class PreRollBuffer:
    """保存最近 N 秒的低分辨率画面，件开始时补进录像开头。"""

    def __init__(self, seconds: float = 3.0, fps: float = 5.0,
                 scale: float = 0.25) -> None:
        seconds = max(0.0, float(seconds))
        self.fps = max(1.0, float(fps))
        self.scale = max(0.1, min(1.0, float(scale)))
        self._frames: deque = deque(maxlen=max(1, int(seconds * self.fps)))
        self._last_t: float | None = None

    def push(self, canvas, t: float) -> None:
        if canvas is None or getattr(canvas, "size", 0) == 0:
            return
        if self._last_t is not None and float(t) - self._last_t < 1.0 / self.fps * 0.9:
            return
        h, w = canvas.shape[:2]
        small = cv2.resize(canvas,
                           (max(2, int(round(w * self.scale))),
                            max(2, int(round(h * self.scale)))),
                           interpolation=cv2.INTER_AREA)
        self._frames.append((float(t), np.ascontiguousarray(small)))
        self._last_t = float(t)

    def snapshot(self) -> list[tuple[float, np.ndarray]]:
        return list(self._frames)

    def clear(self) -> None:
        self._frames.clear()
        self._last_t = None

    def __len__(self) -> int:
        return len(self._frames)


class PresenceDetector:
    """空场基准差分：判定工位是否有件，带“连续 N 帧”去抖。"""

    def __init__(self, empty_ref: str | Path, diff_threshold: float = 12.0,
                 present_frames: int = 4, absent_frames: int = 10) -> None:
        self.threshold = max(0.1, float(diff_threshold))
        self.present_frames = max(1, int(present_frames))
        self.absent_frames = max(1, int(absent_frames))
        self.baseline = None
        self.baseline_path = str(empty_ref or "")
        self.last_diff = 0.0
        self._present_count = 0
        self._absent_count = 0
        self.stable_present = False
        self.stable_absent = True
        self._load()

    def _load(self) -> None:
        path = Path(self.baseline_path)
        if not self.baseline_path or not path.is_file():
            return
        try:
            data = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if image is not None and image.size:
                self.baseline = image
        except Exception:
            self.baseline = None

    @property
    def ready(self) -> bool:
        return self.baseline is not None

    def update(self, rect) -> bool | None:
        """返回当前是否“有件”；没有基准时返回 None。"""
        if self.baseline is None or rect is None or getattr(rect, "size", 0) == 0:
            return None
        gray = rect if rect.ndim == 2 else cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        if gray.shape[:2] != self.baseline.shape[:2]:
            baseline = cv2.resize(self.baseline, (gray.shape[1], gray.shape[0]),
                                  interpolation=cv2.INTER_AREA)
        else:
            baseline = self.baseline
        self.last_diff = float(cv2.mean(cv2.absdiff(gray, baseline))[0])
        present = self.last_diff > self.threshold
        if present:
            self._present_count += 1
            self._absent_count = 0
            if self._present_count >= self.present_frames:
                self.stable_present = True
                self.stable_absent = False
        else:
            self._absent_count += 1
            self._present_count = 0
            if self._absent_count >= self.absent_frames:
                self.stable_absent = True
                self.stable_present = False
        return present

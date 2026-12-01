"""产品流向门控：按指定方向来料、完整到位后建件、确认消失后再等下一件。

与 ``scope.cycle.PresenceDetector`` 的区别
------------------------------------------
* 这里直接看**原始相机画面**里的固定检测窗，不依赖稳像/矫正视图，所以产品
  在窗内移动时也能稳定给出质心、外框和方向；
* 除了“有件/空场”，还给出“从哪边进、往哪边走、是否完整进入、是否停稳、
  是否叠件、是不是从出口侧离开”；
* 所有事件都是**一次/每件**的锁存：``arrive``、``depart`` 各只发一次，
  必须确认空场后才重新武装，避免上一件没走就开始下一件。

检测器/工序 FSM 不在这里推进；引擎收到 ``arrive`` 后先重建基线，等记录真正
建立后才打开证据累计（见 ``ScopePipeline.set_evidence_enabled``）。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# 画面坐标：x 向右，y 向下
_DIRECTIONS = {
    "ltr": (1.0, 0.0),      # 左 -> 右
    "rtl": (-1.0, 0.0),     # 右 -> 左
    "ttb": (0.0, 1.0),      # 上 -> 下
    "btt": (0.0, -1.0),     # 下 -> 上
}

_DIR_LABELS = {"ltr": "左→右", "rtl": "右→左",
               "ttb": "上→下", "btt": "下→上", "none": "不校验"}

_STATE_LABELS = {
    "no_ref": "缺少基准",
    "empty": "等待来料",
    "inbound": "来料中",
    "blocked": "方向异常",
    "arrived": "已到位",
    "leaving": "离开中",
    "error": "门控异常",
}


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _as_float(raw: dict, key: str, default: float,
              lo: float, hi: float) -> float:
    try:
        value = float(raw.get(key, default))
    except (TypeError, ValueError):
        value = default
    return _clamp(value, lo, hi)


def _as_bool(raw: dict, key: str, default: bool) -> bool:
    value = raw.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(value)


def _normalize_window(value) -> tuple:
    """配置里的检测窗：归一化 [x,y,w,h]（0~1）或像素 [x,y,w,h]。

    返回四元组；空/非法返回 ()。
    """
    try:
        vals = [float(v) for v in (value or [])]
    except (TypeError, ValueError):
        return ()
    if len(vals) != 4:
        return ()
    if not all(np.isfinite(vals)):
        return ()
    return tuple(vals)


@dataclass
class FlowConfig:
    """流向门控配置；全部来自 ``config/app.json -> cycle.flow``。"""

    direction: str = "ltr"           # ltr | rtl | ttb | btt | none
    dir_check: str = "strict"        # strict | warn | off
    angle_tol_deg: float = 35.0
    min_travel_px: float = 30.0
    arrive_mode: str = "inside"      # inside | settle
    arrive_hold_s: float = 1.0
    settle_px: float = 6.0
    settle_size_px: float = 10.0
    arrive_area_ratio: float = 0.45
    min_area_ratio: float = 0.06
    max_area_ratio: float = 1.5
    contain_margin_px: float = 8.0
    window_pad_pct: float = 15.0
    window: tuple = ()               # 空=自动；否则 (x,y,w,h)，0~1 或像素
    ref: str = ""
    diff_threshold: float = 12.0
    proc_scale: float = 0.5
    arrive_timeout_s: float = 30.0
    exit_timeout_s: float = 60.0
    gate_view: str = ""
    double_feed_ratio: float = 0.25
    show_overlay: bool = True
    # 与 cycle 顶层共用；由 CycleConfig.from_dict 注入
    present_frames: int = 4
    absent_frames: int = 10

    @classmethod
    def from_dict(cls, data: dict | None) -> "FlowConfig":
        raw = dict(data or {})
        direction = str(raw.get("direction", "ltr") or "ltr").lower()
        if direction not in ("ltr", "rtl", "ttb", "btt", "none"):
            direction = "ltr"
        dir_check = str(raw.get("dir_check", "strict") or "strict").lower()
        if dir_check not in ("strict", "warn", "off"):
            dir_check = "strict"
        arrive_mode = str(raw.get("arrive_mode", "inside") or "inside").lower()
        if arrive_mode not in ("inside", "settle"):
            arrive_mode = "inside"
        return cls(
            direction=direction,
            dir_check=dir_check,
            angle_tol_deg=_as_float(raw, "angle_tol_deg", 35.0, 5.0, 90.0),
            min_travel_px=_as_float(raw, "min_travel_px", 30.0, 0.0, 2000.0),
            arrive_mode=arrive_mode,
            arrive_hold_s=_as_float(raw, "arrive_hold_s", 1.0, 0.0, 30.0),
            settle_px=_as_float(raw, "settle_px", 6.0, 0.5, 200.0),
            settle_size_px=_as_float(raw, "settle_size_px", 10.0, 0.5, 400.0),
            arrive_area_ratio=_as_float(raw, "arrive_area_ratio", 0.45,
                                        0.01, 1.0),
            min_area_ratio=_as_float(raw, "min_area_ratio", 0.06,
                                     0.001, 0.95),
            max_area_ratio=_as_float(raw, "max_area_ratio", 1.5,
                                     0.1, 4.0),
            contain_margin_px=_as_float(raw, "contain_margin_px", 8.0,
                                        0.0, 200.0),
            window_pad_pct=_as_float(raw, "window_pad_pct", 15.0, 0.0, 100.0),
            window=_normalize_window(raw.get("window")),
            ref=str(raw.get("ref", "") or ""),
            diff_threshold=_as_float(raw, "diff_threshold", 12.0, 0.1, 255.0),
            proc_scale=_as_float(raw, "proc_scale", 0.5, 0.1, 1.0),
            arrive_timeout_s=_as_float(raw, "arrive_timeout_s", 30.0,
                                       0.0, 3600.0),
            exit_timeout_s=_as_float(raw, "exit_timeout_s", 60.0,
                                     0.0, 3600.0),
            gate_view=str(raw.get("gate_view", "") or "").strip(),
            double_feed_ratio=_as_float(raw, "double_feed_ratio", 0.25,
                                        0.05, 0.95),
            show_overlay=_as_bool(raw, "show_overlay", True),
        )

    def window_label(self) -> str:
        return _DIR_LABELS.get(self.direction, self.direction)


@dataclass
class FlowState:
    """门控一帧的只读结果；引擎只消费 event/字段，不改门控内部状态。"""

    time: float = 0.0
    state: str = "no_ref"
    ready: bool = False
    present: bool = False
    stable_present: bool = False
    stable_absent: bool = True
    arrived: bool = False
    blocked: bool = False
    event: str = ""                 # arrive | depart | pass_by | wrong_direction
                                    # | double_feed | arrive_timeout | exit_timeout
    detail: str = ""
    area_ratio: float = 0.0
    bbox: tuple = (0, 0, 0, 0)      # 原帧像素 x,y,w,h
    centroid: tuple = (0.0, 0.0)    # 原帧像素
    travel_px: float = 0.0
    angle_deg: float = 0.0          # 位移与配置方向的夹角
    direction_ok: bool = False
    direction_wrong: bool = False
    direction_unknown: bool = False
    settled: bool = False
    settle_s: float = 0.0
    components: int = 0
    exit_wrong: bool = False
    window: tuple = (0, 0, 0, 0)
    window_norm: tuple = (0.0, 0.0, 0.0, 0.0)
    crop: Any = None                # 检测窗原始裁剪（BGR），供采集空场基准
    arrived_at: float = 0.0


def resolve_flow_window(roi, frame_size: tuple[int, int],
                        cfg: FlowConfig) -> tuple[int, int, int, int]:
    """解析检测窗：显式配置优先，否则用标定工件平面外扩。

    ``roi.board_quad`` 在参考帧坐标；``frame_size`` 是当前帧尺寸。两者一般
    相同；实时相机分辨率被改小时按比例缩放。
    """
    fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
    raw = tuple(cfg.window or ())
    if len(raw) == 4:
        x, y, w, h = (float(v) for v in raw)
        if max(abs(x), abs(y), abs(w), abs(h)) <= 1.5:
            x, y, w, h = x * fw, y * fh, w * fw, h * fh
        x0 = int(round(x))
        y0 = int(round(y))
        x1 = int(round(x + w))
        y1 = int(round(y + h))
    else:
        quad = getattr(roi, "board_quad", None)
        if quad is None:
            return (0, 0, fw, fh)
        arr = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
        x0, y0 = arr.min(axis=0)
        x1, y1 = arr.max(axis=0)
        ref_size = tuple(getattr(roi, "frame_size", (fw, fh)) or (fw, fh))
        sx = fw / max(1.0, float(ref_size[0]))
        sy = fh / max(1.0, float(ref_size[1]))
        x0, x1 = x0 * sx, x1 * sx
        y0, y1 = y0 * sy, y1 * sy
        pad_x = (x1 - x0) * cfg.window_pad_pct / 100.0
        pad_y = (y1 - y0) * cfg.window_pad_pct / 100.0
        x0 -= pad_x
        x1 += pad_x
        y0 -= pad_y
        y1 += pad_y
    x0 = max(0, min(fw - 2, int(round(x0))))
    y0 = max(0, min(fh - 2, int(round(y0))))
    x1 = max(x0 + 2, min(fw, int(round(x1))))
    y1 = max(y0 + 2, min(fh, int(round(y1))))
    return (x0, y0, x1 - x0, y1 - y0)


def window_norm(window: tuple, frame_size: tuple[int, int]) -> tuple:
    fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
    x, y, w, h = (float(v) for v in window)
    return (round(x / fw, 6), round(y / fh, 6),
            round(w / fw, 6), round(h / fh, 6))


class FlowGate:
    """按方向/到位/消失规则驱动分件的产品门控。"""

    def __init__(self, cfg: FlowConfig, window: tuple[int, int, int, int],
                 ref: str | Path | None = None,
                 frame_size: tuple[int, int] | None = None) -> None:
        self.cfg = cfg
        self.window = tuple(int(v) for v in window)
        self._frame_size = tuple(int(v) for v in (frame_size or
                                                 (self.window[0] + self.window[2],
                                                  self.window[1] + self.window[3])))
        self.ref_path = str(ref or cfg.ref or "")
        self.error = ""
        self.warning = ""
        self.ready = False
        self._baseline_full = None
        self._baseline_small = None
        self._small_size = None
        self._load_ref()

        self._present_count = 0
        self._absent_count = 0
        self.stable_present = False
        self.stable_absent = True
        self.present_raw = False
        self.episode_active = False
        self.arrived = False
        self.arrived_at = 0.0
        self.blocked = False
        self.blocked_detail = ""
        self.first_centroid: tuple[float, float] | None = None
        self.first_t = 0.0
        self.last_centroid = (0.0, 0.0)
        self.last_bbox = (0, 0, 0, 0)
        self.last_present_t = 0.0
        self.last_travel_px = 0.0
        self.last_angle_deg = 0.0
        self.last_area_ratio = 0.0
        self.last_settled = False
        self.last_direction_ok = False
        self._settle_hist: deque = deque()
        self._wrong_reported = False
        self._double_reported = False
        self._arrive_timeout_reported = False
        self._exit_timeout_reported = False
        self._events: list[dict] = []
        self._last_state = FlowState(state="no_ref" if not self.ready else "empty",
                                     ready=self.ready, window=self.window)

    # ------------------------------------------------------------ 基准
    def _load_ref(self) -> None:
        if not self.ref_path:
            self.error = "未设置流向空场基准"
            return
        path = Path(self.ref_path)
        if not path.is_file():
            self.error = f"空场基准不存在：{self.ref_path}"
            return
        try:
            data = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except (OSError, ValueError) as exc:
            self.error = f"空场基准读取失败：{exc}"
            return
        if image is None or getattr(image, "size", 0) == 0:
            self.error = f"空场基准无法解码：{self.ref_path}"
            return
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        x, y, w, h = self.window
        ih, iw = gray.shape[:2]
        aspect_ref = iw / max(1.0, float(ih))
        aspect_win = w / max(1.0, float(h))
        if abs(aspect_ref - aspect_win) > 0.05 * max(1.0, aspect_win):
            self.error = (f"空场基准尺寸 {iw}x{ih} 与检测窗 {w}x{h} "
                          f"比例不符，请重新采集")
            return
        if (iw, ih) != (w, h):
            gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        self._baseline_full = gray
        self.ready = True
        self.error = ""

    @property
    def window_norm(self) -> tuple:
        return window_norm(self.window, self._last_frame_size())

    def _last_frame_size(self) -> tuple[int, int]:
        # 帧尺寸由 update() 记录；初始化/未喂帧时用检测窗右下角兜底。
        return getattr(self, "_frame_size", (self.window[0] + self.window[2],
                                             self.window[1] + self.window[3]))

    # ------------------------------------------------------------ 主更新
    def update(self, frame_bgr: np.ndarray, t: float) -> FlowState:
        cfg = self.cfg
        x, y, w, h = self.window
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return self._state(t, state="error", detail="无画面")
        fh, fw = frame_bgr.shape[:2]
        self._frame_size = (fw, fh)
        x = max(0, min(fw - 2, x))
        y = max(0, min(fh - 2, y))
        w = max(2, min(fw - x, w))
        h = max(2, min(fh - y, h))
        crop = frame_bgr[y:y + h, x:x + w]
        if crop.ndim == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop
        if self._small_size is None:
            cap = 720.0 / max(1.0, float(max(w, h)))
            scale = max(0.12, min(float(cfg.proc_scale), cap))
            self._small_size = (max(8, int(round(w * scale))),
                                max(8, int(round(h * scale))))
        sw, sh = self._small_size
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        state = self._state(t, state=self._last_state.state, crop=crop,
                            window_norm=window_norm((x, y, w, h), (fw, fh)))
        if not self.ready or self._baseline_full is None:
            self._last_state = self._state(
                t, state="no_ref", detail=self.error, crop=crop,
                window_norm=state.window_norm)
            return self._last_state
        if self._baseline_small is None or self._baseline_small.shape != small.shape:
            self._baseline_small = cv2.resize(
                self._baseline_full, (sw, sh), interpolation=cv2.INTER_AREA)

        diff = cv2.absdiff(small, self._baseline_small)
        _ok, mask = cv2.threshold(diff, float(cfg.diff_threshold), 255,
                                  cv2.THRESH_BINARY)
        k_open = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        kc = max(3, int(round(0.012 * min(sw, sh))))
        if kc % 2 == 0:
            kc += 1
        kc = min(15, kc)
        if kc > 3:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))

        num, _labels, stats, cents = cv2.connectedComponentsWithStats(
            mask, connectivity=8)
        area_total = float(sw * sh)
        min_px = max(6.0, float(cfg.min_area_ratio) * area_total)
        double_px = max(min_px, float(cfg.double_feed_ratio) * area_total)
        comps: list[dict] = []
        big = 0
        for i in range(1, num):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < min_px:
                continue
            bx = stats[i, cv2.CC_STAT_LEFT] * (w / float(sw)) + x
            by = stats[i, cv2.CC_STAT_TOP] * (h / float(sh)) + y
            bw = stats[i, cv2.CC_STAT_WIDTH] * (w / float(sw))
            bh = stats[i, cv2.CC_STAT_HEIGHT] * (h / float(sh))
            cx = float(cents[i, 0]) * (w / float(sw)) + x
            cy = float(cents[i, 1]) * (h / float(sh)) + y
            comps.append({"area": area, "bbox": (bx, by, bw, bh),
                          "centroid": (cx, cy)})
            if area >= double_px:
                big += 1
        present_raw = bool(comps)
        self.present_raw = present_raw

        if present_raw:
            self._present_count += 1
            self._absent_count = 0
            if self._present_count >= max(1, int(self.cfg.present_frames)):
                self.stable_present = True
                self.stable_absent = False
        else:
            self._absent_count += 1
            self._present_count = 0
            if self._absent_count >= max(1, int(self.cfg.absent_frames)):
                self.stable_absent = True
                self.stable_present = False

        event = ""
        detail = ""
        exit_wrong = False
        comps_sorted = sorted(comps, key=lambda c: c["area"], reverse=True)
        largest = comps_sorted[0] if comps_sorted else None

        if present_raw:
            cx, cy = largest["centroid"]
            bbox = largest["bbox"]
            area_ratio = float(largest["area"] / area_total)
            # 手/工具的小块不开启 episode，避免把“手先入画”的质心当成来料起点
            start_area = max(float(self.cfg.min_area_ratio),
                             float(self.cfg.arrive_area_ratio) * 0.5)
            if not self.episode_active and area_ratio >= start_area:
                self.episode_active = True
                self.first_centroid = (cx, cy)
                self.first_t = float(t)
                self.blocked = False
                self.blocked_detail = ""
                self._wrong_reported = False
                self._double_reported = False
                self._arrive_timeout_reported = False
                self._exit_timeout_reported = False
                self._settle_hist.clear()
            self.last_centroid = (cx, cy)
            self.last_bbox = (int(round(bbox[0])), int(round(bbox[1])),
                              int(round(bbox[2])), int(round(bbox[3])))
            self.last_present_t = float(t)

            # ---- 方向 ----
            direction_ok = False
            direction_wrong = False
            direction_unknown = False
            travel = 0.0
            angle = 0.0
            unit = _DIRECTIONS.get(self.cfg.direction)
            if unit is None or self.cfg.dir_check == "off" or self.first_centroid is None:
                direction_ok = True
            else:
                dx = cx - self.first_centroid[0]
                dy = cy - self.first_centroid[1]
                travel = float(np.hypot(dx, dy))
                if travel >= float(self.cfg.min_travel_px):
                    cosv = (dx * unit[0] + dy * unit[1]) / max(1e-6, travel)
                    cosv = float(np.clip(cosv, -1.0, 1.0))
                    angle = float(np.degrees(np.arccos(cosv)))
                    direction_ok = angle <= float(self.cfg.angle_tol_deg)
                    direction_wrong = not direction_ok
                else:
                    direction_unknown = True
            if direction_wrong and self.cfg.dir_check == "strict":
                if not self.blocked:
                    self.blocked = True
                    self.blocked_detail = (
                        f"方向不符：位移与{self.cfg.window_label()}夹角 "
                        f"{angle:.0f}° > {self.cfg.angle_tol_deg:.0f}°")
            if direction_wrong and not self._wrong_reported:
                self._wrong_reported = True
                event = "wrong_direction"
                detail = (f"位移与{self.cfg.window_label()}夹角 {angle:.0f}°"
                          f"（容差 {self.cfg.angle_tol_deg:.0f}°）")
                self._record_event(event, t, detail, cx, cy, area_ratio)

            # ---- 叠件 ----
            if big >= 2 and not self._double_reported and not event:
                self._double_reported = True
                event = "double_feed"
                detail = f"检测窗内出现 {big} 个大连通域"
                self._record_event(event, t, detail, cx, cy, area_ratio)

            # ---- 完整进入 / 面积 / 稳定 ----
            margin = float(self.cfg.contain_margin_px)
            contained = (bbox[0] >= x + margin and bbox[1] >= y + margin
                         and bbox[0] + bbox[2] <= x + w - margin
                         and bbox[1] + bbox[3] <= y + h - margin)
            area_ok = area_ratio >= float(self.cfg.arrive_area_ratio)
            settled = True
            settle_s = 0.0
            if self.cfg.arrive_mode == "settle":
                if contained and area_ok:
                    self._settle_hist.append((float(t), cx, cy,
                                              bbox[2], bbox[3]))
                keep = max(0.0, float(self.cfg.arrive_hold_s))
                while (self._settle_hist
                       and t - self._settle_hist[0][0] > keep + 1e-6):
                    self._settle_hist.popleft()
                if self._settle_hist:
                    settle_s = min(keep, float(t) - self._settle_hist[0][0])
                if keep > 0 and settle_s + 1e-6 < keep:
                    settled = False
                elif len(self._settle_hist) >= 3:
                    arr = np.asarray(self._settle_hist, dtype=np.float64)
                    mean = arr.mean(axis=0)
                    dev = np.hypot(arr[:, 1] - mean[1], arr[:, 2] - mean[2])
                    size_dev = np.maximum(
                        np.abs(arr[:, 3] - mean[3]), np.abs(arr[:, 4] - mean[4]))
                    settled = (float(dev.max()) <= float(self.cfg.settle_px)
                               and float(size_dev.max())
                               <= float(self.cfg.settle_size_px))
            direction_allowed = (not direction_wrong
                                 or self.cfg.dir_check != "strict")
            double_block = big >= 2
            if (not self.arrived and not self.blocked and self.stable_present
                    and contained and area_ok and settled
                    and direction_allowed and not double_block):
                self.arrived = True
                self.arrived_at = float(t)
                self._exit_timeout_reported = False
                # 到位是引擎最关心的事件：即使这一帧刚报过方向警告，也要
                # 让 arrive 送达（方向警告已记入 events，供追溯）。
                event = "arrive"
                detail = (f"完整进入检测窗：面积 {area_ratio * 100:.0f}%"
                          + (f"，静止 {settle_s:.1f}s"
                             if self.cfg.arrive_mode == "settle" else ""))
                if direction_wrong:
                    detail += "（方向警告）"
                self._record_event(event, t, detail, cx, cy, area_ratio)

            if self.arrived:
                state_name = "leaving" if self._absent_count > 0 else "arrived"
                if (self.cfg.exit_timeout_s > 0 and not self._exit_timeout_reported
                        and not event
                        and t - self.arrived_at >= self.cfg.exit_timeout_s):
                    self._exit_timeout_reported = True
                    event = "exit_timeout"
                    detail = f"本件已到位 {t - self.arrived_at:.0f}s 仍未离开"
                    self._record_event(event, t, detail, cx, cy, area_ratio)
            else:
                state_name = "blocked" if self.blocked else "inbound"
                if (self.cfg.arrive_timeout_s > 0
                        and not self._arrive_timeout_reported
                        and not event
                        and t - self.first_t >= self.cfg.arrive_timeout_s):
                    self._arrive_timeout_reported = True
                    event = "arrive_timeout"
                    detail = (f"有件 {t - self.first_t:.0f}s 仍未完整到位"
                              + (f"（{self.blocked_detail}）"
                                 if self.blocked_detail else ""))
                    self._record_event(event, t, detail, cx, cy, area_ratio)
            self.last_travel_px = travel
            self.last_angle_deg = angle
            self.last_area_ratio = area_ratio
            self.last_settled = settled
            self.last_direction_ok = direction_ok
            self._last_state = self._state(
                t, state=state_name, event=event, detail=detail,
                present=True, stable_present=self.stable_present,
                stable_absent=self.stable_absent, arrived=self.arrived,
                blocked=self.blocked, area_ratio=area_ratio, bbox=self.last_bbox,
                centroid=(cx, cy), travel_px=travel, angle_deg=angle,
                direction_ok=direction_ok, direction_wrong=direction_wrong,
                direction_unknown=direction_unknown, settled=settled,
                settle_s=settle_s, components=max(1, big), crop=crop,
                window_norm=window_norm((x, y, w, h), (fw, fh)),
                arrived_at=self.arrived_at)
            return self._last_state

        # ---- 空场 ----
        was_arrived = self.arrived
        was_arrived_at = self.arrived_at
        if self.stable_absent and self.episode_active:
            if was_arrived:
                exit_wrong = not self._exit_ok()
                event = "depart"
                detail = ("产品已离开" if not exit_wrong
                          else "产品从非出口侧消失（方向存疑）")
                self._record_event(event, t, detail, *self.last_centroid, 0.0)
                state_name = "empty"
                self._clear_episode()
            else:
                event = "pass_by"
                detail = "未完整到位就消失，按路过处理，不建件"
                self._record_event(event, t, detail, *self.last_centroid, 0.0)
                state_name = "empty"
                self._clear_episode()
        elif self.arrived:
            exit_wrong = not self._exit_ok()
            state_name = "leaving"
        else:
            state_name = ("blocked" if self.blocked else
                          ("inbound" if self.episode_active else "empty"))
        self._last_state = self._state(
            t, state=state_name, event=event, detail=detail,
            present=False, stable_present=self.stable_present,
            stable_absent=self.stable_absent, arrived=was_arrived,
            blocked=self.blocked, area_ratio=0.0, bbox=self.last_bbox,
            centroid=self.last_centroid, components=0, crop=crop,
            window_norm=window_norm((x, y, w, h), (fw, fh)),
            exit_wrong=exit_wrong, arrived_at=was_arrived_at,
            travel_px=self.last_travel_px, angle_deg=self.last_angle_deg,
            direction_ok=self.last_direction_ok, settled=self.last_settled)
        return self._last_state

    # ------------------------------------------------------------ 内部
    def _state(self, t: float, **kw) -> FlowState:
        base = dict(time=float(t), ready=self.ready, window=self.window,
                    window_norm=kw.pop("window_norm",
                                       window_norm(self.window,
                                                   self._last_frame_size())))
        base.update(kw)
        return FlowState(**base)

    def _record_event(self, event: str, t: float, detail: str,
                      cx: float, cy: float, area_ratio: float) -> None:
        entry = {"t": round(float(t), 3), "kind": str(event),
                 "text": str(detail), "cx": round(float(cx), 1),
                 "cy": round(float(cy), 1),
                 "area": round(float(area_ratio), 4)}
        self._events.append(entry)
        self._events = self._events[-80:]

    def _exit_ok(self) -> bool:
        """产品消失前是否靠近配置方向的出口侧。"""
        unit = _DIRECTIONS.get(self.cfg.direction)
        if unit is None or self.cfg.dir_check == "off":
            return True
        x, y, w, h = self.window
        bx, by, bw, bh = self.last_bbox
        cx, cy = self.last_centroid
        if unit[0] > 0:        # 右
            return (bx + bw >= x + w - 0.15 * w) or (cx >= x + 0.6 * w)
        if unit[0] < 0:        # 左
            return (bx <= x + 0.15 * w) or (cx <= x + 0.4 * w)
        if unit[1] > 0:        # 下
            return (by + bh >= y + h - 0.15 * h) or (cy >= y + 0.6 * h)
        return (by <= y + 0.15 * h) or (cy <= y + 0.4 * h)   # 上

    def _clear_episode(self) -> None:
        self._present_count = 0
        self._absent_count = 0
        self.stable_present = False
        self.stable_absent = True
        self.present_raw = False
        self.episode_active = False
        self.arrived = False
        self.blocked = False
        self.blocked_detail = ""
        self.first_centroid = None
        self.first_t = 0.0
        self._settle_hist.clear()
        self._wrong_reported = False
        self._double_reported = False
        self._arrive_timeout_reported = False
        self._exit_timeout_reported = False
        self.arrived_at = 0.0

    # ------------------------------------------------------------ 退出操作
    def reset(self) -> None:
        """换件/停线时清空 episode，保留空场基准。"""
        self._clear_episode()
        self.last_centroid = (0.0, 0.0)
        self.last_bbox = (0, 0, 0, 0)
        self._events.clear()
        self._last_state = self._state(0.0, state="empty" if self.ready else "no_ref")

    @property
    def events(self) -> list[dict]:
        return list(self._events)

    def status(self) -> dict:
        """给 HTTP /status 与界面用的短状态（JSON 可序列化）。"""
        st = self._last_state
        return {
            "state": st.state,
            "ready": bool(self.ready),
            "present": bool(st.present),
            "arrived": bool(st.arrived),
            "blocked": bool(st.blocked),
            "area_ratio": round(float(st.area_ratio), 4),
            "direction_ok": bool(st.direction_ok),
            "direction": str(self.cfg.direction),
            "window": list(self.window),
            "detail": str(st.detail or self.error or ""),
        }

    # ------------------------------------------------------------ 叠加层
    def draw(self, canvas: np.ndarray) -> None:
        """在画布上画检测窗/方向/状态；只在真正渲染的新帧上调用。"""
        if (not self.cfg.show_overlay or canvas is None
                or getattr(canvas, "size", 0) == 0
                or canvas.ndim != 3):
            return
        x, y, w, h = self.window
        fh, fw = canvas.shape[:2]
        if x >= fw or y >= fh or w <= 0 or h <= 0:
            return
        state = self._last_state.state
        color = {
            "no_ref": (160, 160, 160), "empty": (0, 200, 255),
            "inbound": (0, 200, 255), "blocked": (0, 0, 255),
            "arrived": (0, 220, 0), "leaving": (0, 160, 255),
            "error": (0, 0, 255),
        }.get(state, (0, 200, 255))
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), color, 2)
        unit = _DIRECTIONS.get(self.cfg.direction)
        if unit is not None:
            cx = int(round(x + w * 0.5))
            cy = int(round(y + h * 0.5))
            dx = int(round(unit[0] * min(120, max(35, w * 0.18))))
            dy = int(round(unit[1] * min(120, max(35, h * 0.18))))
            if dx or dy:
                cv2.arrowedLine(canvas, (cx - dx // 2, cy - dy // 2),
                                (cx + dx // 2, cy + dy // 2), color, 2,
                                tipLength=0.35)
        text = f"FLOW {state.upper()}"
        if state not in ("no_ref", "error") and self._last_state.present:
            text += f"  A={self._last_state.area_ratio * 100:.0f}%"
        cv2.putText(canvas, text, (x + 6, max(16, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        if self.blocked_detail and self._last_state.blocked:
            cv2.putText(canvas, "DIRECTION BLOCKED",
                        (x + 6, min(fh - 8, y + h - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

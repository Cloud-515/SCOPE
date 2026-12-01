"""吸尘器识别 + 吸尘头强定位（独立模块）。

用途
----
1. **候选枚举**：黄胶带握把 + 手套锚点 + 灰色管身 + 深色吸头，输出多个候选框。
   供 ``tools/vacuum_head_label.py`` 做成框定图，由人工点选/填涂正确区域。
2. **吸尘头强定位**：在候选内把工作点从“黄胶带中心”推进到“吸嘴口/管端最低点”，
   输出 ``tip / axis / width / conf / bbox``，供吸尘工步或后续铜排工步复用。
3. **时序锁定**：运行时 ``detect()`` 做连续命中锁定、EMA、跳变门控、短暂丢失滑行；
   标注模式直接用 ``candidates()`` 逐帧枚举，不锁。

坐标约定
--------
输入/输出都是**原始帧像素坐标**（不是矫正图、不是半分辨率参考视图）。
如果调用方只有半分辨率参考视图，请把 ``input_scale`` 设为实际缩放比，
或者先映射回原帧再调用。

设计原则
--------
- 不训练模型：全部是颜色/形态/几何规则，阈值集中在 ``DEFAULTS``，可配置。
- 强定位优先：``head`` 阶段优先用深色吸头 + 管端最低点；找不到才退回管端 + 延伸；
  再找不到才退回胶带中心（弱候选，仅用于标注/诊断）。
- 宁缺毋滥：候选可以不输出，但不要把板上的黄色 FPC、连接器、机架黄框当成吸尘器。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np


# ------------------------------------------------------------------ 默认参数
# 说明：以下 px/面积默认值按 **1920x1080 原始帧** 给；半分辨率调用时用
# ``scale_params`` 或直接传 ``input_scale=0.5`` 让内部按比例换算。
DEFAULTS: dict[str, Any] = {
    # ---- 黄胶带（握把）
    "band_h": (18, 40),
    "band_s_min": 110,
    "band_v_min": 110,
    "band_area_min": 250,
    "band_area_max": 15000,
    "band_max_wh": 200,
    "band_aspect": 2.6,
    "band_max_h_over_w": 1.15,
    # ---- 手套锚点（只认暖色低饱和手套，拒绝黄色胶带/工装/料箱）
    "hand_rb_min": 18,
    "hand_rb_max": 70,
    "hand_s_max": 80,
    "hand_v_min": 150,
    "hand_min_area": 800,
    "hand_max_area": 60000,
    "hand_max_wh": 400,
    "hand_gate_px": 240,
    "hand_min_dist_px": 25,
    "hand_below_margin": 30,
    # ---- 灰色管身
    "grey_s_max": 45,
    "grey_v_lo": 80,
    "grey_v_hi": 215,
    "tube_run_min": 36,
    "tube_run_ratio": 0.70,
    "tube_width_lo": 0.30,
    "tube_width_hi": 2.20,
    "tube_width_abs_max": 120,
    "tube_center_pad_px": 4,
    "tube_gap_px": 3,
    # ---- 灰色扁嘴 / 深色吸头
    "head_grey_s_max": 60,
    "head_grey_v_lo": 70,
    "head_grey_v_hi": 185,
    "head_dark_v": 125,
    "head_dark_s": 160,
    "head_area_min": 100,
    "head_area_max": 8000,
    "head_band_area_min": 450,
    "head_tube_len_max": 145,
    "head_tube_width_min": 25,
    "head_max_wh": 150,
    "head_aspect_min": 0.35,
    "head_search_w": 90,
    "head_search_h": 80,
    "head_gate_px": 60,
    "head_tip_extend": 6,
    "head_upscale": 1,
    # ---- 几何校验
    "tip_min_drop": 30,
    "tip_max_extend": 260,
    "width_min": 8.0,
    "width_max": 180.0,
    "board_margin_px": 200,
    # ---- 候选数量
    "max_candidates": 8,
    "dedup_px": 36,
    "bbox_cap_scale": 4.0,
    "bbox_cap_min": 140,
    "no_head_hand_min_px": 60,
    "band_only_band_w": 0.55,
    "band_only_hand_w": 0.45,
    # ---- 多姿态模板尖端精修（profile 来自人工蒙版/尖端）
    "template_profile_path": "",
    "template_gate_px": 80.0,
    "template_score_min": 0.85,
    "template_search_pad": 0.35,
    "template_sqdiff_fallback": 1,
    "template_stride": 1,
    "template_max": 4,
    "tip_require_head": 1,
    # ---- 边缘兜底：手在画面边缘且手附近没有胶带候选时，用模板直接找工具
    "edge_template": 1,
    "edge_template_score_min": 0.95,
    "edge_hand_gate_px": 300,
    "edge_trigger_px": 180,
    "edge_hand_side_frac": 0.45,
    # ---- 运动门控（区分手持工具与板上静止黄条/治具）
    "motion_thr": 14,
    "motion_min": 0.02,
    "motion_full": 0.10,
    "motion_boost": 0.25,
    "static_penalty": 0.35,
    # ---- 时序
    "lock_frames": 3,
    "lock_window_s": 0.6,
    "lock_gate_px": 140.0,
    "unlock_s": 0.5,
    "coast_s": 0.25,
    "ema": 0.5,
    "max_jump_px": 140.0,
    "recheck_px": 120.0,
    "lk_min_pts": 4,
    "lk_err_max": 30.0,
}


# ------------------------------------------------------------------ 数据结构
@dataclass
class VacuumHeadCandidate:
    """一个吸尘器候选。坐标均为原始帧像素。"""

    cand_id: int = 0
    frame_idx: int = 0
    t: float = 0.0
    bbox: tuple = (0, 0, 1, 1)          # 联合框 x,y,w,h
    band_bbox: tuple = (0, 0, 1, 1)
    tube_bbox: tuple | None = None
    head_bbox: tuple | None = None
    band_center: tuple = (0.0, 0.0)
    tube_tip: tuple | None = None
    tip: tuple | None = None            # 吸尘头尖端（强定位结果）
    axis: tuple = (0.0, 1.0)
    width: float = 0.0
    score: float = 0.0
    stage: str = "band"                 # band / tube / head
    source: str = "none"                # dark_head / tube_end / band_only
    reject_reason: str = ""
    features: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _py(asdict(self))


@dataclass
class VacuumHeadResult:
    candidates: list = field(default_factory=list)
    best: VacuumHeadCandidate | None = None
    tip: tuple | None = None
    axis: tuple = (0.0, 1.0)
    width: float = 0.0
    conf: float = 0.0
    locked: bool = False
    in_board: bool = False
    last_info: str = ""

    def to_dict(self) -> dict:
        return {
            "best": self.best.to_dict() if self.best is not None else None,
            "tip": _py(self.tip),
            "axis": _py(self.axis),
            "width": _py(self.width),
            "conf": _py(self.conf),
            "locked": bool(self.locked),
            "in_board": bool(self.in_board),
            "last_info": self.last_info,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def _py(v):
    """把 numpy / tuple 转成可 JSON 序列化的 Python 类型。"""
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _py(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [_py(x) for x in v]
    return v


def _clip_box(x: float, y: float, w: float, h: float,
              W: int, H: int) -> tuple[int, int, int, int]:
    x0 = int(max(0, min(round(x), W - 1)))
    y0 = int(max(0, min(round(y), H - 1)))
    x1 = int(max(x0 + 1, min(round(x + w), W)))
    y1 = int(max(y0 + 1, min(round(y + h), H)))
    return x0, y0, x1 - x0, y1 - y0


def _union(a: tuple | None, b: tuple | None) -> tuple | None:
    if a is None:
        return b
    if b is None:
        return a
    x0 = min(a[0], b[0])
    y0 = min(a[1], b[1])
    x1 = max(a[0] + a[2], b[0] + b[2])
    y1 = max(a[1] + a[3], b[1] + b[3])
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def _expand(box: tuple, margin: int, W: int, H: int) -> tuple:
    return _clip_box(box[0] - margin, box[1] - margin,
                     box[2] + 2 * margin, box[3] + 2 * margin, W, H)


def _dist_point_box(px: float, py: float, box: tuple) -> float:
    x, y, w, h = box
    dx = max(x - px, 0.0, px - (x + w))
    dy = max(y - py, 0.0, py - (y + h))
    return float(np.hypot(dx, dy))


def _imread_u(path: str) -> np.ndarray | None:
    if not os.path.isfile(path):
        return None
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8),
                            cv2.IMREAD_COLOR)
    except Exception:
        return None


def _imread_mask_u(path: str) -> np.ndarray | None:
    if not os.path.isfile(path):
        return None
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8),
                            cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


# --------------------------------------------------------------------- 检测器
class VacuumHeadDetector:
    """吸尘器识别 + 吸尘头强定位。

    典型用法::

        det = VacuumHeadDetector()
        cands = det.candidates(bgr, hsv, gray, frame_idx=i, t=t,
                               include_rejects=True)   # 标注/诊断
        res = det.detect(bgr, hsv, gray, t=t,
                         board_poly=board_quad)        # 运行时强定位
    """

    def __init__(self, params: dict | None = None,
                 input_scale: float = 1.0) -> None:
        self.p = dict(DEFAULTS)
        if params:
            self.p.update({k: v for k, v in params.items() if k in self.p})
        self.input_scale = float(input_scale)
        if abs(self.input_scale - 1.0) > 1e-6:
            self.p = scale_params(self.p, self.input_scale)
        self.reset()
        self.templates = self._load_templates()

    # ------------------------------------------------------------ 生命周期
    def reset(self) -> None:
        self.locked = False
        self.tip: tuple | None = None
        self.axis: tuple = (0.0, 1.0)
        self.width: float = 0.0
        self.conf: float = 0.0
        self.in_board = False
        self.last_info = ""
        self._hits = 0
        self._last_hit_t = -1e9
        self._last_seen = -1e9
        self._track_tip: tuple | None = None
        self._track_band: tuple | None = None
        self._last_t: float | None = None
        self._prev_gray: np.ndarray | None = None
        self._pts: np.ndarray | None = None
        self._band: tuple | None = None
        self._offset = np.zeros(2, np.float32)
        self._template_tick = 0

    # ---------------------------------------------------------- 模板 profile
    def _load_templates(self) -> list[dict]:
        path = str(self.p.get("template_profile_path") or "").strip()
        if not path:
            try:
                from .runtime import workspace_root
                path = str(workspace_root() / "config" / "tools" /
                           "vacuum_body_profile" / "profile.json")
            except Exception:
                path = "config/tools/vacuum_body_profile/profile.json"
        if not os.path.isfile(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return []
        base = os.path.dirname(path)
        s = float(self.input_scale)
        out = []
        for t in data.get("templates", []):
            img = _imread_u(os.path.join(base, str(t.get("image", ""))))
            mask = _imread_mask_u(os.path.join(base, str(t.get("mask", ""))))
            if img is None or mask is None:
                continue
            if abs(s - 1.0) > 1e-6:
                img = cv2.resize(img, None, fx=s, fy=s,
                                 interpolation=cv2.INTER_AREA)
                mask = cv2.resize(mask, None, fx=s, fy=s,
                                  interpolation=cv2.INTER_NEAREST)
            out.append({
                "img": img, "mask": mask,
                "tip": (float(t["tip"][0]) * s, float(t["tip"][1]) * s),
                "band_off": (float(t["band_off"][0]) * s,
                             float(t["band_off"][1]) * s),
                "frame": int(t.get("frame", -1)),
                "id": int(t.get("id", len(out))),
            })
        return self._select_templates(
            out, max(1, int(self.p.get("template_max", 4))))

    @staticmethod
    def _select_templates(templates: list[dict], k: int) -> list[dict]:
        """按姿态特征贪心选 k 个代表模板，控制匹配开销。"""
        if len(templates) <= k:
            return templates
        feats = []
        for t in templates:
            h, w = t["img"].shape[:2]
            feats.append(np.array([
                t["tip"][0] / max(1.0, w), t["tip"][1] / max(1.0, h),
                t["band_off"][0] / max(1.0, w),
                t["band_off"][1] / max(1.0, h),
                h / max(1.0, w)], float))
        med = np.median(np.stack(feats, axis=0), axis=0)
        start = int(np.argmin([float(np.linalg.norm(f - med))
                               for f in feats]))
        sel = [start]
        while len(sel) < k:
            best = None
            for i, f in enumerate(feats):
                if i in sel:
                    continue
                d = min(float(np.linalg.norm(f - feats[j])) for j in sel)
                if best is None or d > best[0]:
                    best = (d, i)
            if best is None:
                break
            sel.append(best[1])
        return [templates[i] for i in sel]

    def _template_tip(self, bgr: np.ndarray, cand: VacuumHeadCandidate) -> bool:
        """用多姿态模板把候选尖端精修到吸嘴接触点。"""
        if not self.templates or cand is None or not cand.bbox:
            return False
        x, y, w, h = [int(round(float(v))) for v in cand.bbox]
        pad = int(float(self.p["template_search_pad"]) * max(w, h))
        tw = max(t["img"].shape[1] for t in self.templates)
        th = max(t["img"].shape[0] for t in self.templates)
        sx0 = max(0, min(x - pad, x + w // 2 - tw // 2))
        sy0 = max(0, min(y - pad, y + h // 2 - th // 2))
        sx1 = min(bgr.shape[1], max(x + w + pad, sx0 + tw + 20))
        sy1 = min(bgr.shape[0], max(y + h + pad, sy0 + th + 20))
        if sx1 - sx0 < tw or sy1 - sy0 < th:
            return False
        search = bgr[sy0:sy1, sx0:sx1]
        gate = float(self.p["template_gate_px"])
        band = cand.band_center
        best = None
        for t in self.templates:
            timg, tmask = t["img"], t["mask"]
            if (timg.shape[0] > search.shape[0] or
                    timg.shape[1] > search.shape[1]):
                continue
            try:
                res = cv2.matchTemplate(search, timg,
                                        cv2.TM_CCORR_NORMED, mask=tmask)
            except cv2.error:
                continue
            _mn, mx, _ml, ml = cv2.minMaxLoc(res)
            pb = (sx0 + ml[0] + t["band_off"][0],
                  sy0 + ml[1] + t["band_off"][1])
            if float(np.hypot(pb[0] - band[0], pb[1] - band[1])) > gate:
                continue
            if best is None or mx > best[0]:
                best = (float(mx), ml, t, "ccorr")
        if best is None and int(self.p["template_sqdiff_fallback"]):
            for t in self.templates:
                timg, tmask = t["img"], t["mask"]
                if (timg.shape[0] > search.shape[0] or
                        timg.shape[1] > search.shape[1]):
                    continue
                try:
                    res = cv2.matchTemplate(search, timg,
                                            cv2.TM_SQDIFF, mask=tmask)
                except cv2.error:
                    continue
                mn, _mx, ml, _xl = cv2.minMaxLoc(res)
                pb = (sx0 + ml[0] + t["band_off"][0],
                      sy0 + ml[1] + t["band_off"][1])
                if float(np.hypot(pb[0] - band[0], pb[1] - band[1])) > gate:
                    continue
                if best is None or mn < best[0]:
                    best = (float(mn), ml, t, "sqdiff")
        if best is None:
            return False
        score, ml, t, method = best
        if (method == "ccorr" and
                score < float(self.p["template_score_min"])):
            return False
        tip = (float(sx0 + ml[0] + t["tip"][0]),
               float(sy0 + ml[1] + t["tip"][1]))
        cand.tip = tip
        cand.source = "template"
        cand.conf = (float(score) if method == "ccorr" else 0.60)
        cand.features["template_id"] = int(t["id"])
        cand.features["template_method"] = method
        cand.features["template_score"] = float(score)
        cand.features["template_conf"] = (
            float(score) if method == "ccorr" else 0.60)
        return True

    def _match_edge_template(self, bgr: np.ndarray, hand: tuple) -> dict | None:
        """手在边缘、附近没有胶带候选时，用模板直接匹配工具本体。"""
        if not self.templates:
            return None
        hx, hy = float(hand[0]), float(hand[1])
        W, H = bgr.shape[1], bgr.shape[0]
        x0 = int(max(0, hx - 120))
        y0 = int(max(0, hy - 140))
        x1 = int(min(W, hx + 340))
        y1 = int(min(H, hy + 340))
        search = bgr[y0:y1, x0:x1]
        if search.size == 0:
            return None
        best = None
        for t in self.templates:
            timg, tmask = t["img"], t["mask"]
            if (timg.shape[0] > search.shape[0] or
                    timg.shape[1] > search.shape[1]):
                continue
            try:
                res = cv2.matchTemplate(search, timg,
                                        cv2.TM_CCORR_NORMED, mask=tmask)
            except cv2.error:
                continue
            _mn, mx, _ml, ml = cv2.minMaxLoc(res)
            pb = (x0 + ml[0] + t["band_off"][0],
                  y0 + ml[1] + t["band_off"][1])
            dh = float(np.hypot(pb[0] - hx, pb[1] - hy))
            if dh > float(self.p["edge_hand_gate_px"]):
                continue
            tip = (x0 + ml[0] + t["tip"][0],
                   y0 + ml[1] + t["tip"][1])
            if not (0 <= tip[0] < W and 0 <= tip[1] < H):
                continue
            if best is None or mx > best["score"]:
                best = dict(score=float(mx), loc=(x0 + ml[0], y0 + ml[1]),
                            tpl=t, band=pb, tip=tip, hand_dist=dh)
        if (best is None or
                best["score"] < float(self.p["edge_template_score_min"])):
            return None
        ax = np.array([best["tip"][0] - best["band"][0],
                       best["tip"][1] - best["band"][1]], np.float32)
        n = float(np.linalg.norm(ax))
        ax = ax / n if n > 1e-6 else np.array([0.0, 1.0], np.float32)
        if ax[1] < 0:
            ax = -ax
        bw, bh = 60, 40
        bx, by = best["band"]
        band_bbox = _clip_box(bx - bw / 2.0, by - bh / 2.0, bw, bh, W, H)
        timg = best["tpl"]["img"]
        bbox = _clip_box(best["loc"][0], best["loc"][1],
                         timg.shape[1], timg.shape[0], W, H)
        ts = best["score"]
        return dict(
            score=float(np.clip(0.55 + 0.3 * (ts - 0.9), 0.4, 0.75)),
            tip=(float(best["tip"][0]), float(best["tip"][1])),
            band_center=(float(bx), float(by)),
            band_bbox=band_bbox, bbox=bbox,
            axis=(float(ax[0]), float(ax[1])),
            width=float(max(8.0, timg.shape[1] * 0.35)),
            template_id=int(best["tpl"]["id"]),
            template_score=float(ts),
            hand_dist=float(best["hand_dist"]),
        )

    def _maybe_template_refine(self, bgr: np.ndarray,
                               cand: VacuumHeadCandidate | None) -> None:
        if not self.templates or cand is None:
            return
        self._template_tick += 1
        stride = max(1, int(self.p["template_stride"]))
        if (self._template_tick - 1) % stride == 0:
            self._template_tip(bgr, cand)

    @staticmethod
    def _cand_conf(cand: VacuumHeadCandidate) -> float:
        if str(getattr(cand, "source", "")) == "template":
            f = getattr(cand, "features", {}) or {}
            return float(f.get("template_conf", cand.score))
        return float(cand.score)

    # -------------------------------------------------------------- 掩膜工具
    def _hand_blobs(self, bgr: np.ndarray, hsv: np.ndarray) -> list[tuple]:
        """手套候选：只认暖色手套（R-B 差 + 低饱和 + 高亮），返回 (x,y,area)。

        不再把蓝色工装/料箱/围栏算作手——现场蓝色大面积物体会把候选锚点
        带到画面右侧的治具上，这是首轮框定图里最明显的误检来源。
        """
        b, g, r = cv2.split(bgr.astype(np.int16))
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        m = (((r - b) > int(self.p["hand_rb_min"])) &
             ((r - b) < int(self.p["hand_rb_max"])) & (r >= g) & (g >= b) &
             (s < int(self.p["hand_s_max"])) &
             (v > int(self.p["hand_v_min"]))).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        n, _lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
        out = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < int(self.p["hand_min_area"]):
                continue
            if area > int(self.p["hand_max_area"]):
                continue
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            if max(w, h) > int(self.p["hand_max_wh"]):
                continue
            out.append((float(cent[i][0]), float(cent[i][1]), area))
        return out

    def _yellow_bands(self, hsv: np.ndarray) -> list[dict]:
        """黄胶带候选：面积/边长/长宽比受限，排除板上大黄 FPC 条。"""
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        h_lo, h_hi = int(self.p["band_h"][0]), int(self.p["band_h"][1])
        yellow = ((h >= h_lo) & (h <= h_hi) &
                  (s >= int(self.p["band_s_min"])) &
                  (v >= int(self.p["band_v_min"]))).astype(np.uint8) * 255
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE,
                                  np.ones((3, 3), np.uint8))
        n, _lab, stats, cent = cv2.connectedComponentsWithStats(yellow, 8)
        out = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < int(self.p["band_area_min"]) or area > int(self.p["band_area_max"]):
                continue
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            hh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if max(w, hh) > int(self.p["band_max_wh"]):
                continue
            if w > float(self.p["band_aspect"]) * max(1, hh):
                continue
            if hh > float(self.p["band_max_h_over_w"]) * max(1, w):
                continue
            out.append(dict(x=x, y=y, w=w, h=hh, area=area,
                            cx=float(cent[i][0]), cy=float(cent[i][1]),
                            edge=0))
        out.sort(key=lambda b: -b["area"])
        return out

    def _tube(self, hsv: np.ndarray, band: dict) -> dict | None:
        """胶带下方的灰色窄管；返回管端 tip、bbox、run_len、grey_frac、width。"""
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        bx, by, bw, bh = band["x"], band["y"], band["w"], band["h"]
        w = max(1, bw)
        x0 = int(max(0, bx - 2.5 * w))
        x1 = int(min(hsv.shape[1], bx + 2.5 * w))
        y0 = int(max(0, by - 0.5 * bh))
        y1 = int(min(hsv.shape[0], by + 4.0 * max(12, bh)))
        if x1 - x0 < 12 or y1 - y0 < 20:
            return None
        gm = ((s[y0:y1, x0:x1] <= int(self.p["grey_s_max"])) &
              (v[y0:y1, x0:x1] >= int(self.p["grey_v_lo"])) &
              (v[y0:y1, x0:x1] <= int(self.p["grey_v_hi"])))
        lx0 = int(max(0, bx - 1.5 * w - x0))
        lx1 = int(min(x1 - x0, bx + 1.5 * w - x0))
        if lx1 <= lx0:
            return None
        sub = gm[:, lx0:lx1]
        widths = sub.sum(axis=1)
        w_lo = max(6, int(float(self.p["tube_width_lo"]) * w))
        w_hi = max(w_lo + 4, int(float(self.p["tube_width_hi"]) * w))
        w_hi = min(w_hi, int(self.p["tube_width_abs_max"]))
        rows = ((widths >= w_lo) & (widths <= w_hi)).astype(np.uint8)
        start_lo = max(0, int(by - y0) - 2)
        best_run = None
        i = start_lo
        gap_need = max(1, int(self.p["tube_gap_px"]))
        while i < len(rows):
            if not rows[i]:
                i += 1
                continue
            j = i
            gap = 0
            while j < len(rows) and (rows[j] or gap < gap_need):
                gap = 0 if rows[j] else gap + 1
                j += 1
            run_end = j - gap
            if best_run is None or run_end - i > best_run[1] - best_run[0]:
                best_run = (i, run_end)
            i = max(j, i + 1)
        if best_run is None:
            return None
        ry0, ry1 = best_run
        run_len = int(ry1 - ry0)
        if run_len < max(int(self.p["tube_run_min"]),
                         int(float(self.p["tube_run_ratio"]) * bh)):
            return None
        tail = sub[max(0, ry1 - 5):ry1 + 1, :]
        ys_t, xs_t = np.nonzero(tail)
        if len(xs_t) < 8:
            return None
        tipx = float(np.median(xs_t)) + x0 + lx0
        tipy = float(ry1) + y0
        ys_r, xs_r = np.nonzero(sub[ry0:ry1 + 1, :])
        if len(xs_r) == 0:
            return None
        tb = (x0 + lx0 + int(xs_r.min()), y0 + ry0 + int(ys_r.min()),
              int(xs_r.max() - xs_r.min() + 1), run_len + 1)
        med_w = float(np.median(widths[ry0:ry1 + 1]))
        return dict(tip=(tipx, tipy), bbox=tb, run_len=run_len,
                    grey_frac=float(gm.mean()), width=med_w,
                    band_width=float(w))

    def _head(self, hsv: np.ndarray, band: dict, tube: dict) -> dict | None:
        """在管端邻域找吸头：灰色扁嘴优先，黑色吸头兜底。

        为什么先找灰嘴
        --------------
        现场吸尘器是“灰色管身 + 同色扁平吸头”，吸头比管身宽、亮度中等；
        板上的黑色 FPC 和亮银焊盘都比它更暗/更亮。先按“中灰 + 宽度适中”
        找，能避免把下方黑色 FPC 当成吸头（首轮误检就是在 y=421 抓到了 FPC）。
        """
        tipx, tipy = tube["tip"]
        W, H = hsv.shape[1], hsv.shape[0]
        sw = int(self.p["head_search_w"])
        sh = int(self.p["head_search_h"])
        x0 = int(max(0, tipx - sw))
        x1 = int(min(W, tipx + sw))
        y0 = int(max(0, tipy - 0.35 * sh))
        y1 = int(min(H, tipy + sh))
        if x1 - x0 < 12 or y1 - y0 < 12:
            return None
        roi = hsv[y0:y1, x0:x1]
        s, v = roi[:, :, 1], roi[:, :, 2]
        grey = ((s <= int(self.p["head_grey_s_max"])) &
                (v >= int(self.p["head_grey_v_lo"])) &
                (v <= int(self.p["head_grey_v_hi"]))).astype(np.uint8) * 255
        dark = ((v <= int(self.p["head_dark_v"])) &
                (s <= int(self.p["head_dark_s"]))).astype(np.uint8) * 255
        # 灰嘴优先；找不到再用深色吸头
        for mask, source in ((grey, "grey_head"), (dark, "dark_head")):
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                    np.ones((3, 3), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                    np.ones((3, 3), np.uint8))
            up = max(1, int(self.p["head_upscale"]))
            if up > 1:
                mask = cv2.resize(mask, None, fx=up, fy=up,
                                  interpolation=cv2.INTER_NEAREST)
            n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
            best = None
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA]) / float(up * up)
                if area < int(self.p["head_area_min"]) or area > int(self.p["head_area_max"]):
                    continue
                x = int(stats[i, cv2.CC_STAT_LEFT]) / up
                y = int(stats[i, cv2.CC_STAT_TOP]) / up
                w = int(stats[i, cv2.CC_STAT_WIDTH]) / up
                hh = int(stats[i, cv2.CC_STAT_HEIGHT]) / up
                if max(w, hh) > int(self.p["head_max_wh"]):
                    continue
                if min(w, hh) < 3:
                    continue
                if min(w, hh) / max(1.0, max(w, hh)) < float(self.p["head_aspect_min"]):
                    continue
                # 注意：stats 的 x/y 是 ROI 内坐标，几何校验要用原帧绝对坐标
                bx = x + x0
                by = y + y0
                box = (bx, by, w, hh)
                # 必须贴着管端，并且从管端向下延伸；不能是左边/上边的板面结构
                d = _dist_point_box(tipx, tipy, box)
                if d > float(self.p["head_gate_px"]):
                    continue
                if by > tipy + float(self.p["head_gate_px"]):
                    continue
                if by + hh < tipy - 6:
                    continue
                # 吸头应大致在管身正下方：中心 x 不能离管端太远
                cx = bx + w / 2.0
                if abs(cx - tipx) > max(1.5 * band["w"], 0.75 * w):
                    continue
                score = ((by + hh) + 0.02 * area - 0.8 * d -
                         0.6 * abs(cx - tipx) / max(1.0, band["w"]))
                if best is None or score > best[0]:
                    best = (score, i, box, area)
            if best is None:
                continue
            _score, i, box, area = best
            comp = (lab == i)
            ys, xs = np.nonzero(comp)
            if len(xs) < 8:
                continue
            y_max = int(ys.max())
            band_px = max(2, int(0.08 * (ys.max() - ys.min() + 1)))
            sel = ys >= (y_max - band_px)
            if not sel.any():
                sel = ys == y_max
            tip = (float(np.median(xs[sel])) / up + x0,
                   float(y_max) / up + y0 + float(self.p["head_tip_extend"]))
            pts = np.column_stack([xs, ys]).astype(np.float32) / float(up)
            try:
                evals, evecs = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
            except np.linalg.LinAlgError:
                continue
            order = np.argsort(evals)
            axis = evecs[:, order[-1]].astype(np.float32)
            if axis[1] < 0:
                axis = -axis
            # 宽度用逐行像素数的中位数，比 PCA 次轴更稳
            rows = np.unique(ys)
            widths = []
            for yy in rows:
                xx = np.nonzero(comp[yy])[0]
                if len(xx) >= 2:
                    widths.append(float(xx.max() - xx.min() + 1))
            width = float(np.median(widths)) if widths else float(box[2])
            width = float(np.clip(width, 4.0, 300.0))
            conf = (0.62 + 0.23 * min(1.0, area / 2500.0) +
                    0.15 * min(1.0, (ys.max() - ys.min() + 1) / (80.0 * up)))
            return dict(tip=tip, bbox=box, axis=(float(axis[0]), float(axis[1])),
                        width=width, conf=float(np.clip(conf, 0.0, 1.0)),
                        source=source, area=float(area))
        return None

    # -------------------------------------------------------------- 候选枚举
    def candidates(self, bgr: np.ndarray, hsv: np.ndarray | None = None,
                   gray: np.ndarray | None = None, t: float = 0.0,
                   frame_idx: int = 0,
                   include_rejects: bool = True,
                   prev_gray: np.ndarray | None = None,
                   require_motion: bool = False,
                   refine: bool = False,
                   board_poly=None) -> list[VacuumHeadCandidate]:
        """枚举吸尘器候选。

        ``include_rejects=True`` 时把“只有胶带/没有灰管”的弱候选也返回，
        用于人工标注负样本；运行时 ``detect()`` 用 ``False``。

        ``prev_gray`` 给上一帧灰度图时启用运动门控：手持工具在动，板上的
        黄色 FPC/工装夹具是静止的。``require_motion=True`` 时静止候选直接
        丢弃（运行时首次锁定用），否则只降分（标注时保留负样本）。
        """
        if hsv is None:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        if gray is None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        motion = None
        if prev_gray is not None and prev_gray.shape == gray.shape:
            motion = (cv2.absdiff(gray, prev_gray) >
                      int(self.p["motion_thr"])).astype(np.uint8)
        hands = self._hand_blobs(bgr, hsv)
        bands = self._yellow_bands(hsv)
        W, H = bgr.shape[1], bgr.shape[0]
        cands: list[VacuumHeadCandidate] = []
        for band in bands:
            hand = None
            for hx, hy, ha in hands:
                if hy > band["cy"] + float(self.p["hand_below_margin"]):
                    continue
                d = float(np.hypot(band["cx"] - hx, band["cy"] - hy))
                if d > float(self.p["hand_gate_px"]):
                    continue
                if d < float(self.p["hand_min_dist_px"]):
                    continue
                # 手不能落在胶带框里：黄色胶带自己也会被暖色掩膜选中
                if (band["x"] - 5 <= hx <= band["x"] + band["w"] + 5 and
                        band["y"] - 5 <= hy <= band["y"] + band["h"] + 5):
                    continue
                if hand is None or d < hand[2]:
                    hand = (hx, hy, d)
            band_bbox = (band["x"], band["y"], band["w"], band["h"])
            base = dict(
                cand_id=0, frame_idx=int(frame_idx), t=float(t),
                band_bbox=band_bbox,
                band_center=(band["cx"], band["cy"]),
            )
            if hand is None:
                if not include_rejects:
                    continue
                cands.append(VacuumHeadCandidate(
                    **base, bbox=_expand(band_bbox, 12, W, H),
                    score=0.10, stage="band", source="band_only",
                    reject_reason="no_hand",
                    features={"band_area": band["area"]}))
                continue
            tube = self._tube(hsv, band)
            if tube is None:
                # 只有胶带、没有灰管：真吸尘器的胶带离手套通常 ≥60px；
                # 贴着手套的“胶带”多是手指/黄 FPC 边缘，直接降级。
                if hand[2] < float(self.p["no_head_hand_min_px"]):
                    if not include_rejects:
                        continue
                    cands.append(VacuumHeadCandidate(
                        **base, bbox=_expand(band_bbox, 12, W, H),
                        score=0.08, stage="band", source="band_only",
                        reject_reason="hand_too_close",
                        features={"band_area": band["area"],
                                  "hand_dist": hand[2]}))
                    continue
                band_score = min(1.0, band["area"] / 1200.0)
                hand_score = max(
                    0.0, 1.0 - hand[2] /
                    max(1.0, float(self.p["hand_gate_px"])))
                score = (float(self.p["band_only_band_w"]) * band_score +
                         float(self.p["band_only_hand_w"]) * hand_score)
                cands.append(VacuumHeadCandidate(
                    **base, bbox=_expand(band_bbox, 16, W, H),
                    score=float(np.clip(score, 0.0, 1.0)),
                    stage="band", source="band_only",
                    reject_reason="no_tube",
                    features={"band_area": band["area"],
                              "hand_dist": hand[2]}))
                continue
            head = self._head(hsv, band, tube)
            pre_reason = ""
            if (head is not None and
                    band["area"] < int(self.p["head_band_area_min"])):
                # 小板面黄条也会凑出“胶带+灰管+深色头”，但胶带面积明显偏小；
                # 标注统计：误检 head 的 band_area 全部 <500，真吸尘器 ≥572。
                pre_reason = "head_band_small"
                head = None
            if (head is not None and
                    tube["run_len"] > int(self.p["head_tube_len_max"])):
                # 灰管一直连到板底：tube_len=150，真 head ≤118
                pre_reason = "head_tube_long"
                head = None
            elif (head is not None and
                  tube["width"] < float(self.p["head_tube_width_min"])):
                # 细线不是握把下的灰管：tube_width=20，真 head ≥29
                pre_reason = "head_tube_narrow"
                head = None
            tube_bbox = tube["bbox"]
            head_bbox = head["bbox"] if head is not None else None
            union = _union(band_bbox, tube_bbox)
            union = _union(union, head_bbox)
            cand_bbox = _expand(union, 12, W, H)
            # 候选框只保留工具附近，避免灰色管身/板面把框拉成半幅画面；
            # 标注时白框必须落在“这一个候选”上，而不是把真工具也圈进来。
            cap = int(max(float(self.p["bbox_cap_min"]),
                          float(self.p["bbox_cap_scale"]) *
                          max(band["w"], band["h"])))
            if cand_bbox[2] > cap or cand_bbox[3] > cap:
                bx0 = int(round(band["cx"] - cap / 2.0))
                by0 = int(round(band["cy"] - 0.25 * cap))
                cand_bbox = _clip_box(bx0, by0, cap, cap, W, H)
            motion_frac = None
            if motion is not None:
                mx, my, mw, mh = cand_bbox
                motion_frac = float(motion[my:my + mh, mx:mx + mw].mean())
            if head is not None:
                tip = head["tip"]
                axis = head["axis"]
                width = head["width"]
                conf = head["conf"]
                source = head["source"]
                stage = "head"
            else:
                tip = (tube["tip"][0],
                       tube["tip"][1] + float(self.p["head_tip_extend"]))
                axis = (0.0, 1.0)
                width = tube["width"]
                conf = 0.50
                source = "tube_end"
                stage = "tube"
            # ---- 几何校验
            reason = pre_reason
            if not reason:
                if tip[1] - band["cy"] < float(self.p["tip_min_drop"]):
                    reason = "tip_too_close_to_band"
                elif abs(tip[0] - tube["tip"][0]) > float(self.p["tip_max_extend"]):
                    reason = "tip_x_far"
                elif tip[1] - tube["tip"][1] > float(self.p["tip_max_extend"]):
                    reason = "tip_y_far"
                elif width < float(self.p["width_min"]) or width > float(self.p["width_max"]):
                    reason = "head_width_out_of_range"
            if reason:
                if not include_rejects:
                    continue
                stage = "tube"
                tip = tube["tip"]
                conf *= 0.6
            # ---- 评分
            band_score = min(1.0, band["area"] / 1200.0)
            tube_score = (min(1.0, tube["run_len"] / 140.0) *
                          min(1.0, tube["grey_frac"] / 0.45))
            hand_score = max(0.0, 1.0 - hand[2] / max(1.0, float(self.p["hand_gate_px"])))
            head_score = conf
            score = (0.25 * band_score + 0.30 * tube_score +
                     0.20 * hand_score + 0.25 * head_score)
            if reason:
                score *= 0.55
            static = False
            if motion_frac is not None:
                static = motion_frac < float(self.p["motion_min"])
                if static:
                    reason = (reason + ";static") if reason else "static"
                    score *= float(self.p["static_penalty"])
                else:
                    score += (float(self.p["motion_boost"]) *
                              min(1.0, motion_frac /
                                  max(1e-6, float(self.p["motion_full"]))))
            if require_motion and static:
                continue
            cands.append(VacuumHeadCandidate(
                **base, bbox=cand_bbox,
                tube_bbox=tube_bbox, head_bbox=head_bbox,
                tube_tip=(float(tube["tip"][0]), float(tube["tip"][1])),
                tip=(float(tip[0]), float(tip[1])),
                axis=(float(axis[0]), float(axis[1])),
                width=float(width), score=float(np.clip(score, 0.0, 1.0)),
                stage=stage, source=source, reject_reason=reason,
                features={"band_area": band["area"],
                          "tube_len": tube["run_len"],
                          "grey_frac": tube["grey_frac"],
                          "tube_width": tube["width"],
                          "hand_dist": hand[2],
                          "head_area": head["area"] if head is not None else 0.0,
                          "motion": motion_frac,
                          "conf": conf}))
        # ---- 边缘兜底：手在画面边缘且手附近没有任何胶带候选时，
        #      用多姿态模板直接找工具本体（不依赖黄胶带）。
        if (int(self.p["edge_template"]) and self.templates and hands):
            side = float(self.p["edge_hand_side_frac"])
            edge_hands = [h for h in hands
                          if h[0] < W * side or h[0] > W * (1.0 - side)]
            if edge_hands:
                hx, hy, ha = max(edge_hands, key=lambda h: h[2])
                trigger = float(self.p["edge_trigger_px"])
                near = any(
                    float(np.hypot(c.band_center[0] - hx,
                                   c.band_center[1] - hy)) <= trigger
                    for c in cands)
                if not near:
                    m = self._match_edge_template(bgr, (hx, hy, ha))
                    if m is not None and board_poly is not None:
                        # 匹配框中心必须在工件平面内，挡掉画面顶部/底部的相似结构
                        try:
                            poly = np.asarray(board_poly, np.float32).reshape(-1, 2)
                            bx, by, bw, bh = m["bbox"]
                            if cv2.pointPolygonTest(
                                    poly, (bx + bw / 2.0, by + bh / 2.0),
                                    False) < 0:
                                m = None
                        except Exception:
                            pass
                    if m is not None:
                        cands.append(VacuumHeadCandidate(
                            cand_id=0, frame_idx=int(frame_idx), t=float(t),
                            bbox=m["bbox"], band_bbox=m["band_bbox"],
                            tube_bbox=None, head_bbox=None,
                            band_center=m["band_center"], tube_tip=None,
                            tip=m["tip"], axis=m["axis"], width=m["width"],
                            score=m["score"], stage="head",
                            source="template", reject_reason="",
                            features={"edge_template": 1,
                                      "template_id": m["template_id"],
                                      "template_score": m["template_score"],
                                      "template_conf": m["template_score"],
                                      "hand_dist": m["hand_dist"],
                                      "band_area": 0}))
        # ---- 去重 + 限数量
        cands.sort(key=lambda c: -c.score)
        kept: list[VacuumHeadCandidate] = []
        for c in cands:
            cx = c.bbox[0] + c.bbox[2] / 2.0
            cy = c.bbox[1] + c.bbox[3] / 2.0
            dup = False
            for k in kept:
                kx = k.bbox[0] + k.bbox[2] / 2.0
                ky = k.bbox[1] + k.bbox[3] / 2.0
                if np.hypot(cx - kx, cy - ky) < float(self.p["dedup_px"]):
                    dup = True
                    break
            if not dup:
                kept.append(c)
            if len(kept) >= int(self.p["max_candidates"]):
                break
        if refine and self.templates:
            for c in kept:
                self._template_tip(bgr, c)
        return kept

    # -------------------------------------------------------------- 强定位
    def detect(self, bgr: np.ndarray, hsv: np.ndarray | None = None,
               gray: np.ndarray | None = None, t: float = 0.0,
               board_poly=None, frame_idx: int = 0) -> VacuumHeadResult:
        """运行时强定位：候选 + 锁定 + EMA + 滑行。

        返回的 ``result.tip`` 是平滑后的吸尘头尖端；``result.best`` 是原始
        候选（含 bbox/axis/width/score/stage）。
        """
        dt = 1.0 / 30.0
        if self._last_t is not None:
            dt = float(np.clip(t - self._last_t, 1e-3, 0.3))
        self._last_t = t
        if hsv is None:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        if gray is None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        cands = self.candidates(bgr, hsv, gray, t=t, frame_idx=frame_idx,
                                include_rejects=False,
                                prev_gray=self._prev_gray,
                                require_motion=not self.locked,
                                board_poly=board_poly)
        if int(self.p.get("tip_require_head", 1)):
            # band/tube 候选的尖端在标注里 0/17 可用；shadow 只信 head 尖端
            cands = [c for c in cands if str(c.stage) == "head"]
        # ---- 未锁定：同一候选连续命中才锁（首次锁定必须看到运动）
        if not self.locked:
            if not cands:
                self._hits = 0
                self._track_tip = None
                self._track_band = None
                self._prev_gray = gray.copy()
                self.last_info = "未找到吸尘器候选"
                return VacuumHeadResult(candidates=[], locked=False,
                                        last_info=self.last_info)
            # 只认与上一帧预锁轨迹相邻的候选，避免把不同位置的假目标累计成 3 次命中
            best = None
            if self._track_tip is not None:
                gate = float(self.p["lock_gate_px"])
                near = []
                for c in cands:
                    d = float(np.hypot(c.tip[0] - self._track_tip[0],
                                       c.tip[1] - self._track_tip[1]))
                    if d <= gate:
                        near.append((d, c))
                if near:
                    near.sort(key=lambda item: item[0])
                    best = near[0][1]
            if best is None:
                # 新轨迹：从当前最高分候选重新开始，不继承旧命中
                best = cands[0]
                self._hits = 1
                self._last_hit_t = t
            elif t - self._last_hit_t > float(self.p["lock_window_s"]):
                self._hits = 1
                self._last_hit_t = t
            else:
                self._hits += 1
                self._last_hit_t = t
            self._track_tip = best.tip
            self._track_band = best.band_center
            self._maybe_template_refine(bgr, best)
            if self._hits < int(self.p["lock_frames"]):
                self._prev_gray = gray.copy()
                self.last_info = f"吸尘器候选 {self._hits}/{int(self.p['lock_frames'])}"
                return VacuumHeadResult(candidates=cands, best=best,
                                        tip=best.tip, axis=best.axis,
                                        width=best.width,
                                        conf=self._cand_conf(best),
                                        locked=False, last_info=self.last_info)
            self.locked = True
            self._last_seen = t
            self.tip = best.tip
            self.axis = best.axis
            self.width = best.width
            self.conf = self._cand_conf(best)
            self._band = (best.band_center, best.band_bbox)
            self._offset = (np.array(best.tip, np.float32) -
                            np.array(best.band_center, np.float32))
            self._init_lk(gray, best.band_center, best.band_bbox)
            self._prev_gray = gray.copy()
            self._update_board(board_poly)
            self.last_info = (f"吸尘头锁定 {self.tip[0]:.0f},{self.tip[1]:.0f} "
                              f"stage={best.stage} score={best.score:.2f}")
            return VacuumHeadResult(candidates=cands, best=best, tip=self.tip,
                                    axis=self.axis, width=self.width,
                                    conf=self.conf, locked=True,
                                    in_board=self.in_board,
                                    last_info=self.last_info)

        # ---- 已锁定：LK 跟踪胶带 + 邻域候选复核
        tracked = self._track(gray)
        pred_band = (tracked if tracked is not None
                     else (self._band[0] if self._band is not None else None))
        best = None
        near = []
        if pred_band is not None:
            recheck = float(self.p["recheck_px"])
            for c in cands:
                d_band = float(np.hypot(c.band_center[0] - pred_band[0],
                                        c.band_center[1] - pred_band[1]))
                if self.tip is None:
                    if d_band <= recheck:
                        near.append((d_band, c))
                    continue
                d_tip = float(np.hypot(c.tip[0] - self.tip[0],
                                       c.tip[1] - self.tip[1]))
                if d_band <= recheck and d_tip <= recheck:
                    near.append((d_tip + 0.5 * d_band, c))
        if near:
            near.sort(key=lambda item: item[0])
            best = near[0][1]
        self._maybe_template_refine(bgr, best)
        if best is not None:
            self._last_seen = t
            obs = np.array(best.tip, np.float32)
            if self.tip is not None:
                a = float(self.p["ema"])
                self.tip = (float((1 - a) * self.tip[0] + a * obs[0]),
                            float((1 - a) * self.tip[1] + a * obs[1]))
            else:
                self.tip = best.tip
            self.axis = best.axis
            self.width = best.width
            self.conf = self._cand_conf(best)
            self._band = (best.band_center, best.band_bbox)
            self._offset = (np.array(best.tip, np.float32) -
                            np.array(best.band_center, np.float32))
            if self._pts is None:
                self._init_lk(gray, best.band_center, best.band_bbox)
        else:
            # 候选丢失：短时沿上一个点滑行
            if t - self._last_seen > float(self.p["unlock_s"]):
                self.locked = False
                self._hits = 0
                self._pts = None
                self._track_tip = None
                self._track_band = None
                self._prev_gray = gray.copy()
                self.last_info = f"吸尘头丢失 {t - self._last_seen:.1f}s"
                return VacuumHeadResult(candidates=cands, best=None,
                                        locked=False, last_info=self.last_info)
            if t - self._last_seen <= float(self.p["coast_s"]) and self.tip is not None:
                self.conf *= 0.8
                self.last_info = "吸尘头短暂丢失，滑行"
            else:
                self.conf *= 0.85
                self.last_info = "吸尘头候选丢失"
        self._prev_gray = gray.copy()
        self._update_board(board_poly)
        return VacuumHeadResult(candidates=cands, best=best, tip=self.tip,
                                axis=self.axis, width=self.width,
                                conf=self.conf, locked=self.locked,
                                in_board=self.in_board,
                                last_info=self.last_info)

    def _update_board(self, board_poly) -> None:
        if self.tip is None or board_poly is None:
            self.in_board = False
            return
        poly = np.asarray(board_poly, np.float32).reshape(-1, 2)
        self.in_board = cv2.pointPolygonTest(
            poly, (float(self.tip[0]), float(self.tip[1])), False) >= 0

    # -------------------------------------------------------------- LK 跟踪
    def _init_lk(self, gray: np.ndarray, band_center: tuple,
                 band_bbox: tuple) -> None:
        x, y = band_center
        r = max(10.0, 0.6 * max(band_bbox[2], band_bbox[3]))
        x0 = int(max(0, x - r))
        y0 = int(max(0, y - r))
        x1 = int(min(gray.shape[1], x + r))
        y1 = int(min(gray.shape[0], y + r))
        if x1 - x0 < 8 or y1 - y0 < 8:
            self._pts = None
            return
        pts = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], maxCorners=40,
                                      qualityLevel=0.05, minDistance=3)
        if pts is None or len(pts) < int(self.p["lk_min_pts"]):
            self._pts = None
            return
        pts[:, 0, 0] += x0
        pts[:, 0, 1] += y0
        self._pts = pts.astype(np.float32)

    def _track(self, gray: np.ndarray) -> tuple | None:
        if self._pts is None or self._prev_gray is None:
            return None
        if self._prev_gray.shape != gray.shape:
            return None
        nxt, st, err = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._pts, None,
            winSize=(21, 21), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        if nxt is None or st is None:
            return None
        good = (st.reshape(-1) > 0) & (err.reshape(-1) < float(self.p["lk_err_max"]))
        if int(good.sum()) < int(self.p["lk_min_pts"]):
            return None
        pts = nxt[good].reshape(-1, 2)
        self._pts = nxt[good].reshape(-1, 1, 2)
        return (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])))


# ------------------------------------------------------------------ 参数缩放
def scale_params(params: dict, scale: float) -> dict:
    """把按 1920x1080 给的 px/面积参数缩放到实际输入分辨率。

    长度类 * scale；面积类 * scale^2。参数名包含 ``area`` 的按面积处理，
    其余含 ``px/w/h/width/height/run/wh/extend/drop`` 的按长度处理。
    """
    out = dict(params)
    s = float(scale)
    s2 = s * s
    for k, v in list(out.items()):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        key = k.lower()
        if "area" in key:
            out[k] = int(round(float(v) * s2)) if isinstance(v, int) else float(v) * s2
        elif any(t in key for t in ("px", "width", "height", "run", "wh",
                                    "extend", "drop", "aspect")):
            # aspect 是比例，不缩放
            if "aspect" in key or "ratio" in key or "frac" in key:
                continue
            out[k] = int(round(float(v) * s)) if isinstance(v, int) else float(v) * s
    return out


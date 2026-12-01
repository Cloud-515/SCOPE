"""目标定位（关键点）：给出"手/涂抹器"在矫正图中的位置。

用途
----
关卡判定（`checkpoint`）、涂抹器热力图（`applicator`）等积木需要知道
"目标当前在哪"，但不关心它"是什么"。本模块只负责给出位置：

* ``HandTarget``       —— 手套颜色 + 时序关联 + 运动门控，输出左右手位置
* ``ApplicatorTarget`` —— 深色末端（吸尘软管 / 吸头）最低点，或用指定颜色定位

坐标统一为**矫正图（工件平面正视图）像素坐标**；与区域矩形同一坐标系。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .detector_blocks import Param


# --------------------------------------------------------------------- 基类
class TargetProvider:
    """目标定位基类。"""

    id = "base"
    name = "目标定位"
    desc = ""
    params: list = []

    def __init__(self, params: dict | None = None) -> None:
        self.p = {pa.key: pa.default for pa in self.params}
        if params:
            self.p.update({k: v for k, v in params.items() if k in self.p})
        self.positions: list = []          # [(x, y), ...] 矫正图坐标
        self.last_info = ""
        self.reset()

    def reset(self) -> None:
        self.positions = []
        self.last_info = ""

    def update(self, bgr: np.ndarray, hsv: np.ndarray, gray: np.ndarray,
               t: float = 0.0, deps: dict | None = None) -> list:
        raise NotImplementedError

    @classmethod
    def schema(cls) -> dict:
        return {"id": cls.id, "name": cls.name, "desc": cls.desc,
                "params": [pa.__dict__ for pa in cls.params]}


# ------------------------------------------------------------- 手部（手套色）
class HandTarget(TargetProvider):
    """手部定位：手套颜色分割 + 时序关联 + 运动门控，输出最多两只手的位置。"""

    id = "hand"
    name = "手部（手套色）"
    desc = ("彩色模式按手套暖色分割；黑白模式改用 MOG2 前景 + 亮度/形状，"
            "配合时序关联与运动门控，输出左右手位置，供关卡 / 接触类判定使用。")
    params = [
        Param("rb_min", "R-B 最小差值", "int", 18, 5, 80, 1,
              help="手套偏暖色，红蓝通道差越大越严格"),
        Param("s_max", "饱和度上限", "int", 150, 60, 255, 5),
        Param("v_min", "亮度下限", "int", 110, 40, 255, 5),
        Param("min_area", "最小面积(像素)", "int", 1200, 200, 40000, 100),
        Param("max_hands", "最多检测几只手", "int", 2, 1, 4, 1),
        Param("gate_px", "与上帧最大位移(像素)", "int", 220, 40, 800, 10,
              help="超出视为换目标，防止乱跳"),
        Param("move_need", "运动门控(像素/帧)", "float", 1.5, 0.0, 20.0, 0.5,
              help="静止的暖色块判为反光，要求目标在近几帧确实在动"),
        Param("half_res", "半分辨率计算(1=是)", "int", 1, 0, 1, 1),
        Param("mono", "黑白模式(1=是)", "int", 0, 0, 1, 1,
              help="用 MOG2 前景 + 亮度代替手套颜色；白手套/银白背景场景用"),
        Param("mono_v_min", "黑白模式亮度下限", "int", 120, 40, 255, 5,
              help="白手套通常明显亮于背景；反光会一起变亮，靠前景/运动剔"),
        Param("mono_contrast", "黑白模式帧差阈值", "int", 12, 2, 80, 1),
        Param("mono_bg_history", "黑白前景历史帧", "int", 300, 30, 1200, 10),
        Param("mono_learn", "黑白前景学习率", "float", 0.002, 0.0005, 0.05, 0.0005,
              help="越小越不容易把停住的手吸收进背景；0.002≈8s 量级"),
        Param("mono_max_area", "黑白单块最大面积", "int", 60000, 3000, 400000, 1000,
              help="滤掉整个人/大袖子；手+前臂通常远小于它"),
        Param("mono_aspect_max", "黑白单块最大长宽比", "float", 4.0, 1.2, 8.0, 0.1),
        Param("mono_fill_min", "黑白单块最小填充率", "float", 0.22, 0.05, 0.9, 0.01),
        Param("mono_bottom_frac", "取手端底部比例", "float", 0.28, 0.05, 0.6, 0.01,
              help="黑白前景常把袖子一起连进来；取连通域最下方这一段的 x 中位数当手"),
        Param("mono_open_px", "黑白开运算核", "int", 15, 3, 41, 2,
              help="切掉细长的袖子/线缆，保留手套块"),
        Param("mono_y_min_frac", "手端最低高度比例", "float", 0.12, 0.0, 0.4, 0.01,
              help="滤掉画面顶部的灯/反光/人体上半身；手通常更靠近工件"),
        Param("mono_local_contrast", "黑白局部对比度", "int", 18, 5, 80, 1,
              help="前景丢失时的兜底：灰度高于局部中值这么多算亮块"),
        Param("mono_fallback", "黑白前景兜底(1=是)", "int", 1, 0, 1, 1),
        Param("mono_work_margin_px", "黑白作业区外扩(px)", "int", 120, 0, 400, 10,
              help="把前景限制在工件平面附近，排除上半身/白大褂；手进入作业区才算"),
        Param("mono_large_fallback", "黑白大块兜底(1=是)", "int", 1, 0, 1, 1,
              help="白大褂和手连成一大块时，取最大块的底端当手；只保证有锚点，精度较低"),
        Param("mono_large_max_area", "黑白大块面积上限", "int", 400000, 10000, 2000000, 5000),
        Param("mono_bg_scale", "黑白背景降采样倍数", "int", 4, 1, 8, 1,
              help="局部中值背景在 1/N 分辨率上算，再上采样；1=不降采样"),
        Param("mono_bg_kernel", "黑白背景中值核", "int", 15, 3, 51, 2,
              help="降采样后的中值核；原图 51 对应 1/4 图的 13~15"),
        Param("mono_fallback_stride", "黑白兜底间隔帧", "int", 3, 1, 10, 1,
              help="局部对比度兜底每 N 帧算一次，中间帧复用；1=每帧"),
    ]

    def __init__(self, params=None) -> None:
        super().__init__(params)
        self._prev: list = []          # 上一帧位置
        self._hist = deque(maxlen=6)
        self._bg = None
        self._bg_shape = None
        self._prev_gray = None
        self._mono_frames = 0
        self._fallback_cache = None
        self._fallback_tick = 0
        self._area_cache = None
        self._area_key = None
        self._work_poly_version = 0
        self.work_poly = None
        self._reset_mono()

    def set_work_area(self, poly) -> None:
        """注入作业区多边形（参考视图坐标）；黑白模式只在区内找手。"""
        self.work_poly = (np.asarray(poly, np.float32).reshape(-1, 2)
                          if poly is not None else None)
        self._work_poly_version += 1
        self._area_cache = None
        self._area_key = None

    def _reset_mono(self) -> None:
        self._prev_gray = None
        self._mono_frames = 0
        self._fallback_cache = None
        self._fallback_tick = 0
        self._bg_shape = None
        if int(self.p.get("mono", 0)):
            self._bg = cv2.createBackgroundSubtractorMOG2(
                history=max(30, int(self.p["mono_bg_history"])),
                varThreshold=16, detectShadows=False)
        else:
            self._bg = None

    def reset(self) -> None:
        super().reset()
        self._prev = []
        self._hist = deque(maxlen=6)
        self.last_mask = None
        self._area_cache = None
        self._area_key = None
        self._reset_mono()

    def _mono_roi(self, shape, scale: float):
        """返回作业区外扩框 + 框内多边形；没有作业区时返回整幅。"""
        h, w = shape[:2]
        if self.work_poly is None:
            return 0, 0, w, h, None
        poly = self.work_poly * float(scale)
        margin = max(0, int(round(float(self.p["mono_work_margin_px"]) * scale)))
        x0 = max(0, int(np.floor(poly[:, 0].min())) - margin)
        y0 = max(0, int(np.floor(poly[:, 1].min())) - margin)
        x1 = min(w, int(np.ceil(poly[:, 0].max())) + margin)
        y1 = min(h, int(np.ceil(poly[:, 1].max())) + margin)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return 0, 0, w, h, None
        return x0, y0, x1, y1, poly

    def _component_bottom(self, lab, stats, i: int, scale: float):
        """在连通域 bbox 内取最下方一段的 x 中位数，避免对整幅做 nonzero。"""
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        sub = (lab[y:y + h, x:x + w] == i)
        ys, xs = np.nonzero(sub)
        if len(xs) < 20:
            return None
        y_max, y_min = int(ys.max()), int(ys.min())
        band = max(2, int((y_max - y_min + 1) * float(self.p["mono_bottom_frac"])))
        sel = ys >= (y_max - band)
        cx = float(np.median(xs[sel])) + x
        cy = float(y_max) + y
        return cx / scale, cy / scale

    def _mono_mask(self, gray: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """黑白手部：只在中值/前景的作业区 ROI 内计算，降低全图开销。"""
        self._mono_frames += 1
        out = np.zeros_like(gray, np.uint8)
        if self._bg is None:
            return out
        x0, y0, x1, y1, poly = self._mono_roi(gray.shape, scale)
        crop = gray[y0:y1, x0:x1]
        if crop.size == 0:
            return out
        if self._bg_shape != crop.shape:
            self._bg = cv2.createBackgroundSubtractorMOG2(
                history=max(30, int(self.p["mono_bg_history"])),
                varThreshold=16, detectShadows=False)
            self._bg_shape = crop.shape
            self._prev_gray = None
            self._mono_frames = 0
            self._fallback_cache = None
        fg = self._bg.apply(crop, learningRate=float(self.p["mono_learn"]))
        bright = (crop >= int(self.p["mono_v_min"])).astype(np.uint8) * 255
        m = cv2.bitwise_and(fg, bright)
        if self._prev_gray is not None and self._prev_gray.shape == crop.shape:
            diff = cv2.absdiff(crop, self._prev_gray)
            moving = (diff > int(self.p["mono_contrast"])).astype(np.uint8) * 255
            m = cv2.bitwise_or(m, cv2.bitwise_and(moving, bright))
        self._prev_gray = crop.copy()
        # 前几帧背景模型未稳定，亮金属会被整块判前景；先不抢判定
        if self._mono_frames <= 3:
            return out
        k = max(3, int(self.p["mono_open_px"]) | 1)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        # 前景丢失（手停住后被 MOG2 吸收）时，用局部对比度找白手套亮块。
        # 优化：背景在 1/N 分辨率上算；兜底每 N 帧更新，中间帧复用缓存。
        if int(self.p["mono_fallback"]) and int((m > 0).sum()) < 200:
            self._fallback_tick += 1
            stride = max(1, int(self.p["mono_fallback_stride"]))
            cache_ok = (self._fallback_cache is not None
                        and self._fallback_cache.shape == crop.shape)
            if (not cache_ok) or (self._fallback_tick % stride == 1):
                ds = max(1, int(self.p["mono_bg_scale"]))
                sw = max(8, crop.shape[1] // ds)
                sh = max(8, crop.shape[0] // ds)
                small = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
                kk = max(3, int(self.p["mono_bg_kernel"]) | 1)
                kk = min(kk, (min(small.shape[:2]) | 1))
                bg_small = cv2.medianBlur(small, kk)
                bg = cv2.resize(bg_small, (crop.shape[1], crop.shape[0]),
                                interpolation=cv2.INTER_LINEAR)
                local = crop.astype(np.int16) - bg.astype(np.int16)
                bright2 = (crop >= int(self.p["mono_v_min"]))
                m2 = ((local > int(self.p["mono_local_contrast"])) &
                      bright2).astype(np.uint8) * 255
                m2 = cv2.morphologyEx(m2, cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                (9, 9)))
                self._fallback_cache = m2
            if self._fallback_cache is not None:
                m = cv2.bitwise_or(m, self._fallback_cache)
        if poly is not None:
            key = (crop.shape, round(float(scale), 3), int(x0), int(y0),
                   int(self._work_poly_version))
            if self._area_cache is None or self._area_key != key:
                area = np.zeros(crop.shape[:2], np.uint8)
                cv2.fillPoly(area, [np.int32(np.round(poly - [x0, y0]))], 255)
                margin = max(0, int(round(float(self.p["mono_work_margin_px"]) * scale)))
                if margin > 1:
                    area = cv2.dilate(
                        area, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                        (margin | 1, margin | 1)))
                self._area_cache = area
                self._area_key = key
            m = cv2.bitwise_and(m, self._area_cache)
        out[y0:y1, x0:x1] = m
        return out

    def _mask(self, bgr: np.ndarray) -> np.ndarray:
        b, g, r = cv2.split(bgr.astype(np.int16))
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m = (((r - b) > int(self.p["rb_min"])) & (r >= g) & (g >= b) &
             (hsv[:, :, 1] < int(self.p["s_max"])) &
             (hsv[:, :, 2] > int(self.p["v_min"]))).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        return m

    def update(self, bgr, hsv, gray, t: float = 0.0, deps: dict | None = None) -> list:
        scale = 0.5 if int(self.p["half_res"]) else 1.0
        img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
            if scale != 1.0 else bgr
        if gray is None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gimg = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA) if scale != 1.0 else gray
        m = self._mono_mask(gimg, scale) if int(self.p["mono"]) else self._mask(img)
        self.last_mask = m.copy()
        n, _lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
        cands = []
        mono = bool(int(self.p["mono"]))
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            area_full = float(area) / scale ** 2
            if area_full < int(self.p["min_area"]):
                continue
            if mono:
                if area_full > int(self.p["mono_max_area"]):
                    continue
                bw = float(stats[i, cv2.CC_STAT_WIDTH])
                bh = float(stats[i, cv2.CC_STAT_HEIGHT])
                if max(bw, bh) / max(1.0, min(bw, bh)) > float(self.p["mono_aspect_max"]):
                    continue
                if area / max(1.0, bw * bh) < float(self.p["mono_fill_min"]):
                    continue
                pt = self._component_bottom(_lab, stats, i, scale)
                if pt is None:
                    continue
                cx, cy = pt
                if cy < gray.shape[0] * float(self.p["mono_y_min_frac"]):
                    continue
                cands.append((cx, cy, area_full))
            else:
                cx, cy = cent[i]
                cands.append((float(cx) / scale, float(cy) / scale, area_full))

        # 白大褂/手臂和手连成一大块时，上面的 max_area/aspect 会把整块滤掉；
        # 这里取最大块的底端当锚点。精度不如彩色手套，但至少不让手部整段消失。
        if (mono and int(self.p["mono_large_fallback"])
                and len(cands) < int(self.p["max_hands"])):
            order = sorted(range(1, n),
                           key=lambda k: int(stats[k, cv2.CC_STAT_AREA]), reverse=True)
            for k in order[:4]:
                area_full = float(stats[k, cv2.CC_STAT_AREA]) / scale ** 2
                if area_full < int(self.p["min_area"]):
                    continue
                if area_full > int(self.p["mono_large_max_area"]):
                    continue
                pt = self._component_bottom(_lab, stats, k, scale)
                if pt is None:
                    continue
                cx, cy = pt
                if cy < gray.shape[0] * float(self.p["mono_y_min_frac"]):
                    continue
                if any(np.hypot(cx - px, cy - py) < float(self.p["gate_px"]) * 0.5
                       for px, py, _a in cands):
                    continue
                cands.append((cx, cy, area_full))
                if len(cands) >= int(self.p["max_hands"]):
                    break

        # 时序关联：优先选择离上帧位置近的候选
        chosen = []
        used = set()
        for px, py in self._prev:
            best, bi = None, -1
            for i, (cx, cy, _a) in enumerate(cands):
                if i in used:
                    continue
                d = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
                if d > float(self.p["gate_px"]):
                    continue
                if best is None or d < best:
                    best, bi = d, i
            if bi >= 0:
                used.add(bi)
                chosen.append(cands[bi][:2])
        # 补足：把没被关联上的大块也算进来（新手进入画面时）
        if len(chosen) < int(self.p["max_hands"]):
            rest = sorted([c for i, c in enumerate(cands) if i not in used],
                          key=lambda c: -c[2])
            for cx, cy, _a in rest:
                if len(chosen) >= int(self.p["max_hands"]):
                    break
                chosen.append((cx, cy))

        # 运动门控
        self._hist.append(list(chosen))
        moved = []
        if len(self._hist) >= 3:
            prev_frame = self._hist[-2]
            for cx, cy in chosen:
                best = 1e9
                for qx, qy in prev_frame:
                    best = min(best, ((cx - qx) ** 2 + (cy - qy) ** 2) ** 0.5)
                moved.append(best)
        else:
            moved = [999.0] * len(chosen)
        keep = [c for c, d in zip(chosen, moved) if d >= float(self.p["move_need"])]
        # 若全部被判静止，则保留（长时间按住不动的场景）
        self.positions = keep if keep else chosen
        self._prev = list(self.positions)
        self.last_info = (f"检测到 {len(self.positions)} 只手"
                          f"（候选 {len(cands)}，被运动门控剔除 {len(chosen) - len(keep)}"
                          + ("，黑白" if int(self.p["mono"]) else "，彩色") + "）")
        return self.positions


# --------------------------------------------------- 涂抹器（深色末端 / 指定色）
class ApplicatorTarget(TargetProvider):
    """涂抹器（吸尘吸头 / 擦拭工具）定位：取深色或指定颜色区域的最低点作为工作端。"""

    id = "applicator"
    name = "涂抹器末端"
    desc = ("定位吸尘器吸头 / 擦拭工具的工作端：取深色（或指定颜色）区域的最低点"
            "（最靠近工件的那一端），供涂抹范围热力图使用。")
    params = [
        Param("use_color", "用指定颜色(0=深色)", "int", 0, 0, 1, 1),
        Param("h_lo", "色相下限 H", "int", 0, 0, 179, 1),
        Param("h_hi", "色相上限 H", "int", 179, 0, 179, 1),
        Param("s_min", "饱和度下限 S", "int", 60, 0, 255, 5),
        Param("v_max", "深色判定上限 V", "int", 95, 20, 200, 5,
              help="use_color=0 时生效：亮度低于该值算深色"),
        Param("min_area", "最小面积(像素)", "int", 800, 100, 60000, 100),
        Param("max_area", "最大面积(像素)", "int", 200000, 2000, 999999, 1000,
              help="过大通常是机架/背景的整块暗区，需排除"),
        Param("margin_px", "允许超出作业区(像素)", "int", 90, 0, 400, 10,
              help="末端必须落在作业区外扩这么多像素以内，排除画面外围的暗区"),
        Param("tip_band", "取最低点比例(0~1)", "float", 0.06, 0.01, 0.5, 0.01,
              help="在区域底部该比例高度内的像素取质心，抗噪"),
        Param("gate_px", "与上帧最大位移(像素)", "int", 400, 50, 1200, 20),
        Param("half_res", "半分辨率计算(1=是)", "int", 1, 0, 1, 1),
    ]

    def __init__(self, params=None) -> None:
        super().__init__(params)
        self.work_area: list = []      # 由运行时注入（矫正图坐标多边形）
        self._prev: tuple | None = None

    def reset(self) -> None:
        super().reset()
        self._prev = None

    def set_work_area(self, polygon: list) -> None:
        self.work_area = [[float(x), float(y)] for x, y in polygon] if polygon else []

    def _in_work_area(self, x: float, y: float) -> bool:
        if not self.work_area:
            return True
        margin = float(self.p["margin_px"])
        poly = np.array(self.work_area, dtype=np.float32)
        if cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= -margin:
            return True
        # 也允许"在作业区上方"（吸头抬起时）
        ys = poly[:, 1]
        x0, x1 = poly[:, 0].min(), poly[:, 0].max()
        return (x0 - margin <= x <= x1 + margin) and (y < ys.min() + margin)

    def update(self, bgr, hsv, gray, t: float = 0.0, deps: dict | None = None) -> list:
        scale = 0.5 if int(self.p["half_res"]) else 1.0
        img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
            if scale != 1.0 else bgr
        h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        if int(self.p["use_color"]):
            m = cv2.inRange(h, np.array([int(self.p["h_lo"]), int(self.p["s_min"]), 0]),
                            np.array([int(self.p["h_hi"]), 255, 255]))
        else:
            m = (h[:, :, 2] < int(self.p["v_max"])).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, _lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)

        cands = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA] / scale ** 2
            if not (int(self.p["min_area"]) <= area <= int(self.p["max_area"])):
                continue
            x, y, w, hh = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
            band = max(2, int(hh * float(self.p["tip_band"])))
            sub = (m[y + hh - band:y + hh, x:x + w] > 0)
            if sub.any():
                ys, xs = np.where(sub)
                cx, cy = x + float(xs.mean()), y + hh - band + float(ys.mean())
            else:
                cx, cy = cent[i]
            cx, cy = cx / scale, cy / scale
            if not self._in_work_area(cx, cy):
                continue
            cands.append((cx, cy, area))

        self.positions = []
        if not cands:
            self.last_info = "未检测到涂抹器（候选均超出作业区）"
            return self.positions

        # 时序优先：贴近上帧位置者优先，其次面积大的
        if self._prev is not None:
            px, py = self._prev
            cands.sort(key=lambda c: (((c[0] - px) ** 2 + (c[1] - py) ** 2) ** 0.5
                                      if ((c[0] - px) ** 2 + (c[1] - py) ** 2) ** 0.5
                                      <= float(self.p["gate_px"]) else 1e6))
        else:
            cands.sort(key=lambda c: -c[2])
        cx, cy, area = cands[0]
        self.positions = [(cx, cy)]
        self._prev = (cx, cy)
        self.last_info = f"涂抹器末端 ({cx:.0f}, {cy:.0f})，暗区面积 {area:.0f}"
        return self.positions


# ------------------------------------------- 目标：手持棒状工具（吸尘器杆 / 撬棒）
def _safe_crop(img: np.ndarray, x0: int, y0: int, x1: int, y1: int):
    """边界安全的切片：手在画面边缘时也不会越界崩溃（建议 4）。"""
    h, w = img.shape[:2]
    x0 = max(0, min(int(x0), w - 1))
    y0 = max(0, min(int(y0), h - 1))
    x1 = max(x0 + 1, min(int(x1), w))
    y1 = max(y0 + 1, min(int(y1), h))
    return img[y0:y1, x0:x1], x0, y0, x1, y1


class RodToolTarget(TargetProvider):
    """手持棒状工具定位：以手为锚点，在邻域内找「黄黑相间 / 深色细长」的杆状物。

    为什么这样做
    ------------
    实测发现：全局找「最大深色块」会被画面里的机架暗区（8~12 万像素）抢走；
    而吸尘器杆本身是**黄黑相间**的，且其黄色段的色相 H≈27~32，
    与工件上黄色 FPC 条（H≈19~24）可分。因此改为：
    手部定位（已可靠）→ 手邻域内提取工具掩膜 → 连通域筛选 → 拟合轴线 → 取离手最远的端点。
    """

    id = "rod_tool"
    name = "手持棒状工具（吸尘器杆）"
    desc = ("以手为锚点，在手邻域内识别「黄黑相间 / 深色细长」的杆状工具，"
            "输出工作端（吸头/杆头）位置。比全局找深色块稳定得多。")
    depends = "hand"          # 需要手部定位结果

    params = [
        # ---- 颜色：工具黄段与黑段
        Param("h_lo", "工具黄段色相下限 H", "int", 18, 0, 179, 1,
              help="实测吸尘器杆 H≈27~32，工件 FPC 条 H≈19~24"),
        Param("h_hi", "工具黄段色相上限 H", "int", 40, 0, 179, 1),
        Param("s_min", "饱和度下限 S", "int", 90, 0, 255, 5),
        Param("v_min", "亮度下限 V", "int", 110, 0, 255, 5),
        Param("dark_v", "黑段判定上限 V", "int", 95, 20, 200, 5),
        # ---- 建议1：形态学核
        Param("morph_kernel", "闭运算核(0=自动)", "int", 0, 0, 21, 1,
              help="仅用于连通黄段与黑段之间的小断层；核太大会把背景也连进来，建议 5~11"),
        Param("morph_scale", "自适应核系数(×手框宽)", "float", 0.06, 0.02, 0.2, 0.01,
              help="自动核 = clamp(手框宽×该系数, 5, 11)"),
        Param("link_dilate", "暗段与黄段的关联半径", "int", 25, 5, 80, 5,
              help="只保留贴着黄段的暗像素（杆的黑节），排除远处的机架暗区/阴影"),
        Param("min_pixels", "最少工具像素", "int", 60, 20, 5000, 10),
        Param("gap_px", "容忍断裂(像素)", "int", 14, 2, 60, 2,
              help="手套/阴影会把工具与手分开，膨胀这么大再判断连通"),
        Param("use_dark", "并入暗段(1=是)", "int", 1, 0, 1, 1,
              help="吸尘器杆是黄黑相间的，并入暗段更完整；若波纹软管干扰可关掉"),
        Param("ray_step", "射线扫描步长(px)", "int", 4, 2, 12, 1),
        Param("ray_band_dilate", "射线容差(像素)", "int", 9, 3, 31, 2,
              help="工具掩膜先膨胀这么多再做射线采样，容忍杆的宽度"),
        Param("min_reach", "最短连续触达(px)", "int", 45, 15, 400, 5,
              help="低于该值视为没找到杆"),
        Param("min_hit_frac", "射线命中率下限", "float", 0.65, 0.2, 1.0, 0.05,
              help="连续段内工具像素的命中比例，太低说明是断续噪声"),
        Param("min_aspect", "主轴细长比(λ1/λ2)", "float", 1.4, 1.0, 8.0, 0.1,
              help="PCA 主次特征值之比，低于该值视为团状而非杆状"),
        Param("exclude_board", "排除工件平面内像素(1=是)", "int", 0, 0, 1, 1,
              help="默认关：吸尘时吸嘴本来就在板面上，排除会把杆尖裁掉；"
                   "只有做笔/撬棒目标且 FPC 干扰严重时才开"),
        Param("tip_mode", "工作端选择", "choice", "lowest", 0, 1, 1,
              choices=["lowest", "farthest"],
              help="lowest=取最靠近板面（图像下方）的端点，适合吸尘器；"
                   "farthest=取离手最远的端点，适合单端棒状工具"),
        Param("tip_band", "最低点取点比例", "float", 0.10, 0.02, 0.5, 0.01,
              help="在工具最低的该比例高度内取中位 x，抗噪"),
        Param("board_shrink", "工件区收缩(像素)", "int", 18, 0, 120, 2,
              help="作业区向内收缩这么多再排除，保留工件边缘外的一小圈"),
        # ---- 搜索与筛选
        Param("win_scale", "搜索窗倍数(×手框)", "float", 2.5, 1.2, 6.0, 0.1),
        Param("win_min", "搜索窗最小边长(px)", "int", 300, 100, 900, 20),
        Param("min_area", "连通域面积下限", "int", 120, 30, 5000, 10),
        Param("max_area", "连通域面积上限", "int", 3000, 200, 60000, 100,
              help="滤掉工件 FPC 条（面积常达数千）"),
        Param("min_elong", "最小长宽比", "float", 1.8, 1.0, 8.0, 0.1),
        Param("hand_touch_px", "工具须紧邻手(px)", "int", 70, 10, 300, 5,
              help="离手最近的工具像素必须在此距离内——手里握着的工具一定贴着手套，"
                   "可排除画面里其它黄色/深色大结构（如机架黄框）"),
        Param("max_dist_hand", "工具像素离手上限(px)", "int", 180, 60, 1200, 20,
              help="超过该距离的工具像素不参与 PCA，避免远处大结构把主轴带偏"),
        Param("exclude_hand", "剔除手框内像素(1=是)", "int", 0, 0, 1, 1,
              help="默认关：手与工具是同一连通体，剔除会切断连通性"),
        # ---- 建议2：长度外推兜底
        Param("extrapolate", "启用长度外推兜底(1=是)", "int", 1, 0, 1, 1,
              help="吸头探入缝隙时掩膜会偏短，按历史杆长沿轴线外推补上"),
        Param("len_ratio", "低于历史均长的该比例即外推", "float", 0.5, 0.1, 1.0, 0.05),
        Param("len_history", "杆长历史样本数", "int", 30, 5, 200, 5),
        Param("max_extrap", "单次外推上限(px)", "int", 400, 50, 1200, 20),
        # ---- 建议3：时序
        Param("ema", "时序平滑系数 α", "float", 0.4, 0.05, 1.0, 0.05),
        Param("max_jump", "端点最大跳变(px)", "int", 120, 20, 600, 10),
        Param("max_turn", "轴线最大转角(度)", "float", 45.0, 5.0, 90.0, 1.0),
    ]

    def __init__(self, params=None) -> None:
        super().__init__(params)
        self.work_area: list = []      # 由运行时注入（参考视图坐标的作业区多边形）
        self._len_hist = deque(maxlen=int(self.p["len_history"]))
        self._prev_tip = None
        self._prev_dir = None
        self._cold = True          # 冷启动：第一帧直接信任观测（α=1）
        self.extrapolated = 0

    def set_work_area(self, polygon: list) -> None:
        self.work_area = [[float(x), float(y)] for x, y in polygon] if polygon else []

    def reset(self) -> None:
        super().reset()
        self._len_hist = deque(maxlen=int(self.p["len_history"]))
        self._prev_tip = None
        self._prev_dir = None
        self._cold = True
        self.extrapolated = 0

    # ------------------------------------------------------------- 工具掩膜
    def _hand_box(self, warm: np.ndarray, hand: tuple) -> tuple:
        """用暖色掩膜估计手框，供搜索窗与自适应核使用。"""
        n, lab, stats, cent = cv2.connectedComponentsWithStats(warm, 8)
        hx, hy = hand
        best = None
        for i in range(1, n):
            cx, cy = cent[i]
            d = float(np.hypot(cx - hx, cy - hy))
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 200:
                continue
            if best is None or d < best[0]:
                best = (d, stats[i])
        if best is None:
            return int(hx - 60), int(hy - 60), 120, 120
        x, y, w, h = best[1][0], best[1][1], best[1][2], best[1][3]
        return int(x), int(y), int(w), int(h)

    def _tool_mask(self, win_bgr: np.ndarray, win_hsv: np.ndarray,
                   hand_local: tuple, hand_box: tuple,
                   win_origin: tuple = (0, 0)) -> np.ndarray:
        V = win_hsv[:, :, 2]
        yellow = cv2.inRange(win_hsv,
                             np.array([int(self.p["h_lo"]), int(self.p["s_min"]),
                                       int(self.p["v_min"])]),
                             np.array([int(self.p["h_hi"]), 255, 255]))
        dark = (V < int(self.p["dark_v"])).astype(np.uint8) * 255
        if int(self.p["use_dark"]) and int(self.p["link_dilate"]) > 0:
            near_y = cv2.dilate(yellow, np.ones((int(self.p["link_dilate"]) | 1,) * 2,
                                                np.uint8))
            tool = cv2.bitwise_or(yellow, cv2.bitwise_and(dark, near_y))
        else:
            tool = yellow.copy()

        if int(self.p["exclude_hand"]):
            b, g, r = cv2.split(win_bgr.astype(np.int16))
            S = win_hsv[:, :, 1]
            warm = (((r - b) > 18) & (r >= g) & (g >= b) &
                    (S < 150) & (V > 110)).astype(np.uint8) * 255
            warm = cv2.dilate(warm, np.ones((9, 9), np.uint8))
            tool = cv2.bitwise_and(tool, cv2.bitwise_not(warm))

        # 建议1：核尺寸自适应，但必须**小而有界**——核太大会把背景一起连进来
        k = int(self.p["morph_kernel"])
        if k <= 0:
            k = int(round(hand_box[2] * float(self.p["morph_scale"])))
        k = max(3, min(21, k) | 1)
        # 排除工件平面内的像素（FPC 黄条旁的黑色塑料会被误当"杆"）
        if int(self.p["exclude_board"]) and self.work_area:
            poly = np.array(self.work_area, np.float32) - np.array(win_origin, np.float32)
            inner = np.zeros(win_hsv.shape[:2], np.uint8)
            cv2.fillPoly(inner, [np.int32(np.round(poly))], 255)
            sh = int(self.p["board_shrink"])
            if sh > 0:
                inner = cv2.erode(inner, np.ones((sh | 1, sh | 1), np.uint8))
            tool = cv2.bitwise_and(tool, cv2.bitwise_not(inner))

        tool = cv2.morphologyEx(tool, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        tool = cv2.morphologyEx(tool, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return tool, yellow

    # --------------------------------------------------------------- 主流程
    def update(self, bgr, hsv, gray, t: float = 0.0, deps: dict | None = None) -> list:
        hands = list((deps or {}).get("hand", []))
        self.positions = []
        if not hands:
            self.last_info = "未检测到手 → 无法定位手持工具"
            self._cold = True
            return self.positions

        H, W = gray.shape[:2]
        best = None
        for hp in hands:
            hx, hy = float(hp[0]), float(hp[1])
            # 先估手框（用一个小窗，边界安全）
            probe, px0, py0, _, _ = _safe_crop(bgr, hx - 90, hy - 90, hx + 90, hy + 90)
            if probe.size == 0:
                continue
            ph = cv2.cvtColor(probe, cv2.COLOR_BGR2HSV)
            b, g, r = cv2.split(probe.astype(np.int16))
            warm = (((r - b) > 18) & (r >= g) & (g >= b) &
                    (ph[:, :, 1] < 150) & (ph[:, :, 2] > 110)).astype(np.uint8) * 255
            hb = self._hand_box(warm, (hx - px0, hy - py0))
            hbx, hby, hbw, hbh = hb[0] + px0, hb[1] + py0, hb[2], hb[3]
            hbw = max(60, hbw)
            hbh = max(60, hbh)

            # 搜索窗（建议4：边界安全）
            half_x = max(int(self.p["win_min"]) // 2, int(hbw * float(self.p["win_scale"])))
            half_y = max(int(self.p["win_min"]) // 2, int(hbh * float(self.p["win_scale"])))
            win, x0, y0, x1, y1 = _safe_crop(bgr, hx - half_x, hy - half_y,
                                             hx + half_x, hy + half_y)
            if win.size == 0:
                continue
            win_hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
            hl = (hx - x0, hy - y0)
            hbl = (hbx - x0, hby - y0, hbw, hbh)

            # ---- 先按“吸头黄段”直接找：吸尘器杆身是灰色，黄段在吸头端，
            # 杆身会把吸头和手隔开，单纯靠“与手连通”会永远找不到吸头。
            yel = cv2.inRange(win_hsv,
                              np.array([int(self.p["h_lo"]), int(self.p["s_min"]),
                                        int(self.p["v_min"])]),
                              np.array([int(self.p["h_hi"]), 255, 255]))
            ny, lab_y, sty, cty = cv2.connectedComponentsWithStats(yel, 8)
            ybest = None
            for ky in range(1, ny):
                ay = int(sty[ky, cv2.CC_STAT_AREA])
                wy, hy_ = int(sty[ky, 2]), int(sty[ky, 3])
                if ay < 60 or ay > 6000:
                    continue
                if wy > 180 or hy_ > 180 or max(wy, hy_) > 8 * max(1, min(wy, hy_)):
                    continue
                d = float(np.hypot(cty[ky][0] - hl[0], cty[ky][1] - hl[1]))
                if d > float(self.p["max_dist_hand"]):
                    continue
                bottom = float(sty[ky, cv2.CC_STAT_TOP] + sty[ky, cv2.CC_STAT_HEIGHT])
                if bottom < hl[1] - 20:
                    continue
                if ybest is None or bottom > ybest[0]:
                    ybest = (bottom, ky)
            if ybest is not None:
                ky = ybest[1]
                cys, cxs = np.nonzero(lab_y == ky)
                ty_max = int(cys.max())
                band = max(2, int((cys.max() - cys.min() + 1) *
                                  float(self.p["tip_band"])))
                sel = cys >= (ty_max - band)
                if not sel.any():
                    sel = cys == ty_max
                A = np.array([float(np.median(cxs[sel])) + x0,
                              float(ty_max) + y0], np.float64)
                hand_p = np.array([hx, hy], np.float64)
                # 黄段下面通常还有一截黑色吸嘴：沿同一 x 向下找连续的暗段，
                # 把端点补到真正的吸嘴尖，而不是停在黄色装饰环上。
                tx_loc = int(round(A[0] - x0))
                ty_loc = int(round(A[1] - y0))
                xs0 = max(0, tx_loc - 25)
                xs1 = min(win_hsv.shape[1], tx_loc + 25)
                ys0 = min(win_hsv.shape[0] - 1, ty_loc + 2)
                ys1 = min(win_hsv.shape[0], ty_loc + 60)
                if xs1 > xs0 and ys1 > ys0:
                    sub_v = win_hsv[ys0:ys1, xs0:xs1, 2]
                    dark = sub_v < int(self.p["dark_v"])
                    rows = np.nonzero(dark.any(axis=1))[0]
                    if len(rows):
                        run_end = int(rows[0])
                        for rr in rows[1:]:
                            if int(rr) == run_end + 1:
                                run_end = int(rr)
                            else:
                                break
                        cols = np.nonzero(dark[run_end])[0]
                        if len(cols):
                            A = np.array([float(np.median(cols)) + xs0 + x0,
                                          float(run_end) + ys0 + y0], np.float64)
                length = float(np.hypot(*(A - hand_p)))
                if length >= int(self.p["min_reach"]):
                    score = float(length) * int(sty[ky, cv2.CC_STAT_AREA]) / \
                        (1.0 + length / 300.0)
                    if best is None or score > best["score"]:
                        best = dict(score=score, tip=A, other=A, hand=hand_p,
                                    elong=1.0, area=int(sty[ky, cv2.CC_STAT_AREA]),
                                    d_hand=0.0)
                    continue

            tool, yellow_win = self._tool_mask(win, win_hsv, hl, hbl, (x0, y0))

            # ---- 工具像素必须紧邻手，且在合理距离内
            ys, xs = np.nonzero(tool)
            if len(xs) < int(self.p["min_pixels"]):
                continue
            d2 = (xs - hl[0]) ** 2 + (ys - hl[1]) ** 2
            if float(np.sqrt(d2.min())) > float(self.p["hand_touch_px"]):
                continue                      # 这团东西没贴着手 → 不是手持工具
            near = d2 <= float(self.p["max_dist_hand"]) ** 2
            xs, ys = xs[near], ys[near]
            if len(xs) < int(self.p["min_pixels"]):
                continue
            # ---- 从手连通生长：工具与手是同一个连通体
            b_, g_, r_ = cv2.split(win.astype(np.int16))
            S_ = win_hsv[:, :, 1]
            V_ = win_hsv[:, :, 2]
            warm = (((r_ - b_) > 18) & (r_ >= g_) & (g_ >= b_) &
                    (S_ < 150) & (V_ > 110)).astype(np.uint8) * 255
            if int(self.p["exclude_hand"]):
                warm_for_mask = cv2.dilate(warm, np.ones((9, 9), np.uint8))
                tool = cv2.bitwise_and(tool, cv2.bitwise_not(warm_for_mask))
            else:
                tool = tool.copy()

            gap = max(2, int(self.p["gap_px"]))
            # 手 + 工具 一起膨胀后求连通，只保留与手连通的部分
            blob = cv2.bitwise_or(tool, warm)
            blob = cv2.morphologyEx(blob, cv2.MORPH_CLOSE,
                                    np.ones((gap | 1, gap | 1), np.uint8))
            n_lab, lab = cv2.connectedComponents(blob, 8)
            # 手所在连通域的标签
            hx_i = int(np.clip(round(hl[0]), 0, lab.shape[1] - 1))
            hy_i = int(np.clip(round(hl[1]), 0, lab.shape[0] - 1))
            seed = int(lab[hy_i, hx_i])
            if seed == 0:
                # 手心位置恰好落在空洞：取手区域内出现最多的标签
                vals, cnts = np.unique(lab[warm > 0], return_counts=True)
                cand = [(c, v) for v, c in zip(vals, cnts) if v > 0]
                if not cand:
                    continue
                seed = max(cand)[1]
            same = (lab == seed)
            tool_in = np.logical_and(tool > 0, same)
            ys_, xs_ = np.nonzero(tool_in)
            if len(xs_) < int(self.p["min_pixels"]):
                continue
            d2_ = (xs_ - hl[0]) ** 2 + (ys_ - hl[1]) ** 2
            near = d2_ <= float(self.p["max_dist_hand"]) ** 2
            if not near.any():
                continue
            xs_n, ys_n = xs_[near], ys_[near]
            if str(self.p["tip_mode"]) == "lowest":
                # 吸尘器杆两端都有东西（吸嘴 + 软管/手柄），取靠近板面的
                # 下端，而不是离手最远的上端。
                y_max = int(ys_n.max())
                band = max(2, int((ys_n.max() - ys_n.min() + 1) *
                                  float(self.p["tip_band"])))
                sel = ys_n >= (y_max - band)
                if not sel.any():
                    sel = ys_n == y_max
                tx = int(round(float(np.median(xs_n[sel]))))
                ty = y_max
                length = float(np.hypot(tx - hl[0], ty - hl[1]))
            else:
                far_i = int(np.argmax(d2_[near]))
                length = float(np.sqrt(d2_[near][far_i]))
                tx, ty = int(xs_n[far_i]), int(ys_n[far_i])
            if length < int(self.p["min_reach"]):
                continue
            A = np.array([tx + x0, ty + y0], np.float64)
            hand_p = np.array([hx, hy], np.float64)
            score = float(length) * len(xs_) / (1.0 + length / 300.0)
            if best is None or score > best["score"]:
                best = dict(score=score, tip=A, other=A, hand=hand_p,
                            elong=1.0, area=len(xs_), d_hand=0.0)

        if best is None:
            self.last_info = "手邻域内未找到棒状工具"
            self._cold = True
            return self.positions

        tip = best["tip"].astype(np.float64)
        hand_p = best["hand"].astype(np.float64)
        length = float(np.hypot(*(tip - hand_p)))
        note = ""

        # 建议2：长度外推兜底（吸头探入缝隙 → 掩膜偏短）
        if int(self.p["extrapolate"]) and len(self._len_hist) >= 5:
            avg = float(np.mean(self._len_hist))
            if length < avg * float(self.p["len_ratio"]) and length > 1.0:
                dirv = (tip - hand_p) / length
                ext = min(avg, length + float(self.p["max_extrap"]))
                tip = hand_p + dirv * ext
                length = ext
                self.extrapolated += 1
                note = f"（掩膜偏短，按历史杆长 {avg:.0f}px 外推）"
        if length > 20:
            self._len_hist.append(length)

        # 建议3：冷启动 / 跳变恢复 → 直接信任观测
        dirv = (tip - hand_p) / max(1e-6, length)
        alpha = float(self.p["ema"])
        reason = ""
        if self._cold or self._prev_tip is None:
            alpha, reason = 1.0, "冷启动"
        else:
            jump = float(np.hypot(*(tip - self._prev_tip)))
            turn = float(np.degrees(np.arccos(np.clip(np.dot(dirv, self._prev_dir), -1, 1)))) \
                if self._prev_dir is not None else 0.0
            if jump > float(self.p["max_jump"]) or turn > float(self.p["max_turn"]):
                alpha, reason = 1.0, "跳变恢复"
        if alpha < 1.0:
            tip = self._prev_tip * (1 - alpha) + tip * alpha
        self._prev_tip = tip
        self._prev_dir = dirv
        self._cold = False

        self.positions = [(float(tip[0]), float(tip[1]))]
        self.last_info = (f"杆长 {length:.0f}px 长宽比 {best['elong']:.1f} 离手 {best['d_hand']:.0f}px "
                          f"α={alpha:.1f}"
                          + (f" [{reason}]" if reason else "") + note)
        return self.positions


# ------------------------------------------- 目标：吸尘吸头（吸嘴口 / 轴线 / 宽度）
@dataclass
class NozzleState:
    """吸头定位结果（参考视图缩放坐标系）。"""
    tip: tuple | None = None          # 吸嘴口（最靠近板面的那一端）
    hand_tip: tuple | None = None     # 手套最低点（仅作兜底/诊断）
    axis: tuple = (0.0, 1.0)          # 工具主轴单位向量
    width: float = 40.0               # 吸头在参考视图里的宽度（px）
    conf: float = 0.0
    source: str = "none"              # tool | hand | predicted | none


class NozzleTarget(TargetProvider):
    """吸尘吸头定位：手套做锚点，黄黑吸嘴口做主体，输出轴线/宽度/置信度。

    为什么在参考视图里做
    --------------------
    吸头是离开工件平面的立体物，投影到矫正图会被拉花；参考视图是稳像后的
    相机视角，形状不失真。定位完把吸嘴口再映射回矫正图坐标。

    为什么不是"手套最低点"就够了
    ----------------------------
    手套最低点只是手的下缘；吸嘴可能探出 100~200px。这里在手的邻域里找
    「黄段 + 贴黄段的暗段」连通体，用 PCA 主轴和端点取吸嘴口；找不到工具时
    默认**不**回退到手（`allow_hand=0`），避免其它工序的手部动作被当成吸尘。
    """

    id = "nozzle"
    name = "吸尘吸头（吸嘴口）"
    desc = ("在稳像参考视图里定位吸尘吸头：手套锚点 + 黄黑吸嘴 PCA 轴线，"
            "输出吸嘴口、轴线、宽度、置信度；带时序平滑与短暂丢失滑行。")
    params = [
        Param("glove_rb", "手套 R-B 下限", "int", 15, 0, 60, 1),
        Param("glove_s_max", "手套饱和度上限", "int", 110, 40, 220, 5),
        Param("glove_v_min", "手套亮度下限", "int", 120, 60, 220, 5),
        Param("glove_min_area", "手套最小面积(px)", "int", 200, 50, 8000, 50),
        Param("h_lo", "工具黄段 H 下限", "int", 20, 0, 179, 1,
              help="吸尘器杆实测 H≈27~32；工件 FPC 黄条 H≈19~24，靠长宽比再分"),
        Param("h_hi", "工具黄段 H 上限", "int", 45, 0, 179, 1),
        Param("s_min", "工具黄段 S 下限", "int", 70, 0, 255, 5),
        Param("tool_v", "工具黄段 V 下限 / 黑段上限", "int", 80, 20, 220, 5),
        Param("tool_gate", "工具离手上限(px)", "int", 180, 40, 600, 10),
        Param("link_dilate", "黑段与黄段关联半径", "int", 15, 5, 60, 5,
              help="黄色杆身下方的黑色杆节要与黄段连成一体；太大容易连到板面 FPC"),
        Param("min_elong", "工具主轴细长比下限", "float", 1.8, 1.0, 8.0, 0.1,
              help="排除手套上的黄色小块/圆形色斑"),
        Param("min_axis_y", "主轴最小竖直分量", "float", 0.2, 0.0, 0.9, 0.05,
              help="排除板面水平走向的黄色 FPC 条（主轴几乎水平）"),
        Param("motion_thr", "运动判定阈值", "int", 20, 5, 60, 5),
        Param("tool_motion_min", "工具自身运动占比", "float", 0.03, 0.0, 0.5, 0.01,
              help="手持工具随手动；静止的板面 FPC 即使颜色像也会被排除"),
        Param("use_hose", "用黑色波纹软管做锚点", "int", 1, 0, 1, 1,
              help="吸嘴一定接在软管末端附近；板面黄色 FPC 不会"),
        Param("hose_v", "软管亮度上限 V", "int", 90, 20, 200, 5),
        Param("hose_min_area", "软管最小面积(px)", "int", 2000, 300, 60000, 100),
        Param("hose_gate", "吸嘴离软管末端上限(px)", "int", 90, 20, 300, 5),
        Param("hose_period", "软管掩膜更新间隔(帧)", "int", 5, 1, 20, 1,
              help="软管位置变化慢，隔几帧重算一次即可"),
        Param("tip_extend_px", "吸嘴头延伸长度(px)", "int", 45, 0, 140, 5,
              help="黄色握把底部到吸嘴口还差一段黑色吸嘴头；沿画面下方延伸这么多"),
        Param("tip_band", "吸嘴口取点比例", "float", 0.08, 0.02, 0.5, 0.01),
        Param("prefer_tool", "优先黄黑工具色(1=是)", "int", 1, 0, 1, 1),
        Param("allow_hand", "找不到工具时回退到手(1=是)", "int", 0, 0, 1, 1,
              help="默认关：防止其它工序的手部动作被算成吸尘"),
        Param("ema", "时序平滑系数 α", "float", 0.5, 0.05, 1.0, 0.05),
        Param("max_jump_px", "端点最大跳变(px)", "int", 220, 40, 800, 10),
        Param("max_speed_px_s", "最大速度(px/s)", "float", 900.0, 100.0, 4000.0, 50.0),
        Param("coast_s", "短暂丢失滑行时长(s)", "float", 0.2, 0.0, 1.0, 0.05),
        Param("mono", "黑白模式(1=是)", "int", 0, 0, 1, 1,
              help="黑白模式用前景/亮度找手套，吸嘴退化为手套最低点+延伸"),
        Param("mono_v_min", "黑白手套亮度下限", "int", 120, 40, 255, 5),
    ]

    def __init__(self, params=None) -> None:
        self.state = NozzleState()
        self._tip: np.ndarray | None = None
        self._vel = np.zeros(2, np.float32)
        self._width = 40.0
        self._axis = np.array([0.0, 1.0], np.float32)
        self._last_seen = -1e9
        self._t: float | None = None
        self._reject_streak = 0
        self._prev_gray = None
        self._hose_tick = 0
        self._hose_cache = None
        self.last_hose_tip = None
        self._mono_hand = None
        super().__init__(params)
        if int(self.p["mono"]):
            # 黑白模式没有黄色吸嘴可找：退回手套定位 + 固定延伸，
            # 并强制 allow_hand，避免吸尘工步整段失效。
            self.p["prefer_tool"] = 0
            self.p["allow_hand"] = 1
            self._mono_hand = HandTarget({
                "mono": 1, "mono_v_min": int(self.p["mono_v_min"]),
                "max_hands": 2, "half_res": 1,
            })

    def reset(self) -> None:
        super().reset()
        self.state = NozzleState()
        self._tip = None
        self._vel = np.zeros(2, np.float32)
        self._width = 40.0
        self._axis = np.array([0.0, 1.0], np.float32)
        self._last_seen = -1e9
        self._t = None
        self._reject_streak = 0
        self._prev_gray = None
        self._hose_tick = 0
        if self._mono_hand is not None:
            self._mono_hand.reset()
        self._hose_cache = None
        self.last_hose_tip = None

    def set_work_area(self, poly) -> None:
        if self._mono_hand is not None:
            self._mono_hand.set_work_area(poly)

    def set_hand_target(self, hand) -> None:
        """复用主流水线的黑白 HandTarget，避免吸尘阶段重复做前景/中值。"""
        if hand is not None:
            self._mono_hand = hand

    # ------------------------------------------------------------ 手套/工具
    def _glove_mask(self, bgr: np.ndarray, hsv: np.ndarray) -> np.ndarray:
        b, g, r = cv2.split(bgr.astype(np.int16))
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        m = (((r - b) > int(self.p["glove_rb"])) & (r >= g) & (g >= b) &
             (s < int(self.p["glove_s_max"])) & (v > int(self.p["glove_v_min"]))
             ).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        return m

    def _lowest_point(self, comp: np.ndarray, x0: int, y0: int) -> tuple | None:
        ys, xs = np.nonzero(comp)
        if len(xs) == 0:
            return None
        y1 = int(ys.max())
        band = max(2, int((ys.max() - ys.min() + 1) * float(self.p["tip_band"])))
        sel = ys >= (y1 - band)
        if not sel.any():
            sel = ys == y1
        return (float(np.median(xs[sel])) + x0, float(y1) + y0)

    def _tool_candidate(self, hsv: np.ndarray, glove: np.ndarray,
                        hand_c: tuple, prev_tip: tuple | None = None,
                        motion: np.ndarray | None = None,
                        hose_tip: tuple | None = None) -> dict | None:
        yellow = cv2.inRange(
            hsv, np.array([int(self.p["h_lo"]), int(self.p["s_min"]),
                           int(self.p["tool_v"])]),
            np.array([int(self.p["h_hi"]), 255, 255]))
        dark = (hsv[:, :, 2] < int(self.p["tool_v"])).astype(np.uint8) * 255
        link = int(self.p["link_dilate"]) | 1
        tool = cv2.bitwise_or(yellow, cv2.bitwise_and(
            dark, cv2.dilate(yellow, np.ones((link, link), np.uint8))))
        # 不再减手套：吸嘴本来就握在手里，减掉会把真正的吸嘴一起删掉
        n, lab, stats, cent = cv2.connectedComponentsWithStats(tool, 8)
        hx, hy = hand_c
        min_elong = float(self.p["min_elong"])
        best = None
        for k in range(1, n):
            area = int(stats[k, cv2.CC_STAT_AREA])
            x = int(stats[k, 0])
            y = int(stats[k, 1])
            w, h = int(stats[k, 2]), int(stats[k, 3])
            if area < 80 or area > 6000:
                continue
            # 排除 FPC 长黄条：太宽/太扁/太长
            if w > 180 or h > 180 or max(w, h) > 8 * max(1, min(w, h)):
                continue
            cx, cy = cent[k]
            if float(np.hypot(cx - hx, cy - hy)) > float(self.p["tool_gate"]):
                continue
            d_hose = 0.0
            if hose_tip is not None:
                dx = max(x - hose_tip[0], 0.0, hose_tip[0] - (x + w))
                dy = max(y - hose_tip[1], 0.0, hose_tip[1] - (y + h))
                d_hose = float(np.hypot(dx, dy))
            bottom = float(stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT])
            # 取更靠近板面的那一段（吸嘴），而不是离手最近的握把
            if bottom < hy - 20:
                continue
            comp = lab[stats[k, 1]:stats[k, 1] + h, stats[k, 0]:stats[k, 0] + w] == k
            ys, xs = np.nonzero(comp)
            if len(xs) < 20:
                continue
            if motion is not None:
                mfrac = float(motion[stats[k, 1]:stats[k, 1] + h,
                                     stats[k, 0]:stats[k, 0] + w][comp].mean())
                if mfrac < float(self.p["tool_motion_min"]):
                    continue
            pts = np.column_stack([xs, ys]).astype(np.float32)
            try:
                evals, evecs = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
            except np.linalg.LinAlgError:
                continue
            order = np.argsort(evals)
            elong = float(evals[order[-1]] / max(1e-6, evals[order[0]]))
            if elong < min_elong:
                continue
            if abs(float(evecs[1, order[-1]])) < float(self.p["min_axis_y"]):
                continue
            # 时序连续性优先：贴着上帧吸嘴的候选胜出；冷启动才按“最低”选
            dprev = (float(np.hypot(cx - prev_tip[0], cy - prev_tip[1]))
                     if prev_tip is not None else 0.0)
            key = (0.6 * dprev + 0.4 * d_hose, -bottom)
            if best is None or key < best[0]:
                best = (key, k, evals[order[0]], evecs[:, order[-1]], elong, bottom)
        if best is None:
            return None
        key, k, lam_min, axis, elong, bottom = best
        comp = lab == k
        ys, xs = np.nonzero(comp)
        if len(xs) < 20:
            return None
        tip = self._lowest_point(comp, 0, 0)
        if tip is None:
            return None
        # 黄色握把底部 → 吸嘴口：沿画面下方补一段黑色吸嘴头长度
        tip = (float(tip[0]), float(tip[1]) + float(self.p["tip_extend_px"]))
        # 宽度：PCA 次轴 + bbox 短边兜底（弯曲/分段时 PCA 会偏小）
        w = int(stats[k, 2])
        h = int(stats[k, 3])
        width = max(float(np.sqrt(max(0.0, lam_min)) * 3.46), 0.8 * min(w, h))
        width = float(np.clip(width, 12.0, 140.0))
        if axis[1] < 0:                 # 统一指向画面下方
            axis = -axis
        conf = 0.70 + min(0.25, float(stats[k, cv2.CC_STAT_AREA]) / 4000.0)
        if elong < 1.5:
            conf *= 0.8
        if width > 110:
            conf *= 0.85
        return {"tip": tip, "axis": (float(axis[0]), float(axis[1])),
                "width": width, "conf": float(min(1.0, conf)),
                "area": int(stats[k, cv2.CC_STAT_AREA])}

    # -------------------------------------------------------------- 主流程
    def update(self, bgr, hsv, gray, t: float = 0.0, deps: dict | None = None) -> list:
        dt = 1.0 / 30.0
        if self._t is not None:
            dt = float(np.clip(t - self._t, 1e-3, 0.2))
        self._t = t

        motion = None
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            motion = cv2.absdiff(gray, self._prev_gray) > int(self.p["motion_thr"])
            motion = cv2.dilate(motion.astype(np.uint8),
                                np.ones((3, 3), np.uint8)) > 0
        self._prev_gray = gray.copy()

        # 黑色波纹软管：真空工具专用锚点（板面 FPC/黄色工装不会接软管）。
        # 位置变化慢，按 hose_period 帧更新一次，其余帧用缓存。
        self._hose_tick += 1
        hose_tip = self._hose_cache
        if (int(self.p["use_hose"]) and
                self._hose_tick % max(1, int(self.p["hose_period"])) == 1):
            dark_h = (hsv[:, :, 2] < int(self.p["hose_v"])).astype(np.uint8) * 255
            n_h, lab_h, stats_h, _ = cv2.connectedComponentsWithStats(dark_h, 8)
            best_h = None
            Hh = gray.shape[0]
            for kh in range(1, n_h):
                area = int(stats_h[kh, cv2.CC_STAT_AREA])
                if area < int(self.p["hose_min_area"]):
                    continue
                xh, yh = int(stats_h[kh, 0]), int(stats_h[kh, 1])
                wh, hh = int(stats_h[kh, 2]), int(stats_h[kh, 3])
                if wh > 320 or hh < 80 or hh < 1.2 * wh:
                    continue
                if yh > Hh * 0.35:
                    continue
                bottom = yh + hh
                if best_h is None or bottom > best_h[0]:
                    best_h = (bottom, kh, xh, yh, wh, hh)
            if best_h is not None:
                _b, kh, xh, yh, wh, hh = best_h
                comp_h = lab_h[yh:yh + hh, xh:xh + wh] == kh
                hose_tip = self._lowest_point(comp_h, xh, yh)
            self._hose_cache = hose_tip
        self.last_hose_tip = hose_tip

        hand_ok = False
        hand_c = (0.0, 0.0)
        hand_tip = None
        glove = None
        if self._mono_hand is not None:
            hands = self._mono_hand.update(bgr, hsv, gray, t)
            if hands:
                hand_ok = True
                hand_c = (float(hands[0][0]), float(hands[0][1]))
                hand_tip = (hand_c[0], hand_c[1] + float(self.p["tip_extend_px"]))
            glove = np.zeros(gray.shape[:2], np.uint8)
        else:
            glove = self._glove_mask(bgr, hsv)
            n, _lab, stats, cent = cv2.connectedComponentsWithStats(glove, 8)
            best_g = None
            for kg in range(1, n):
                area = int(stats[kg, cv2.CC_STAT_AREA])
                if area < int(self.p["glove_min_area"]):
                    continue
                xg, yg = int(stats[kg, 0]), int(stats[kg, 1])
                wg, hg = int(stats[kg, 2]), int(stats[kg, 3])
                comp_g = _lab[yg:yg + hg, xg:xg + wg] == kg
                mfrac = (float(motion[yg:yg + hg, xg:xg + wg][comp_g].mean())
                         if motion is not None else 1.0)
                # 手是“大的 + 在动的”；避免粉色电芯/黄色工装抢到最大块
                score = area * (1.0 + 3.0 * mfrac)
                if best_g is None or score > best_g[0]:
                    best_g = (score, kg, comp_g, (xg, yg, wg, hg))
            if best_g is not None:
                kg, comp_g, (xg, yg, wg, hg) = best_g[1], best_g[2], best_g[3]
                hand_ok = True
                hand_c = (float(cent[kg][0]), float(cent[kg][1]))
                hand_tip = self._lowest_point(comp_g, xg, yg)

        cand = None
        if int(self.p["prefer_tool"]) and hand_ok:
            prev = (tuple(self._tip) if self._tip is not None else None)
            cand = self._tool_candidate(hsv, glove, hand_c, prev, motion, hose_tip)
        if cand is not None:
            obs = np.asarray(cand["tip"], np.float32)
            conf = float(cand["conf"])
            source = "tool"
            self._axis = np.asarray(cand["axis"], np.float32)
            self._width = 0.8 * self._width + 0.2 * float(cand["width"])
        elif hand_ok and int(self.p["allow_hand"]) and hand_tip is not None:
            obs = np.asarray(hand_tip, np.float32)
            conf = 0.42 if self._mono_hand is not None else 0.30
            source = "hand"
            self._axis = np.array([0.0, 1.0], np.float32)
        else:
            obs = None
            conf = 0.0
            source = "none"

        if obs is not None:
            H, W = gray.shape[:2]
            if self._tip is None:
                tip = obs
                self._vel[:] = 0.0
                self._reject_streak = 0
            else:
                pred = self._tip + self._vel * dt
                d = float(np.linalg.norm(obs - pred))
                pred_ok = (-40 <= pred[0] <= W + 40 and -40 <= pred[1] <= H + 40)
                if d > float(self.p["max_jump_px"]):
                    self._reject_streak += 1
                    # 连续拒绝/预测出界时硬重锁，避免“越预测越远、真值一直被拒”的死循环
                    if self._reject_streak >= 3 or not pred_ok:
                        tip = obs
                        self._vel[:] = 0.0
                        self._reject_streak = 0
                        source = "tool" if cand is not None else "hand"
                    else:
                        tip = pred
                        conf *= 0.5
                        source = "predicted"
                else:
                    self._reject_streak = 0
                    alpha = float(self.p["ema"])
                    tip = self._tip + alpha * (obs - self._tip)
                    vel = (tip - self._tip) / dt
                    vmax = float(self.p["max_speed_px_s"])
                    sp = float(np.linalg.norm(vel))
                    if sp > vmax:
                        vel *= vmax / max(1e-6, sp)
                    self._vel = vel.astype(np.float32)
            self._tip = tip.astype(np.float32)
            self._last_seen = t
        else:
            # 短暂丢失：沿速度滑行，最多 coast_s；滑出画面就立即放弃
            keep = (self._tip is not None and
                    t - self._last_seen <= float(self.p["coast_s"]))
            if keep:
                H, W = gray.shape[:2]
                pred = self._tip + self._vel * dt
                if (-40 <= pred[0] <= W + 40 and -40 <= pred[1] <= H + 40):
                    self._tip = pred.astype(np.float32)
                    self._vel *= 0.9
                    conf = 0.40
                    source = "predicted"
                else:
                    keep = False
            if not keep:
                self._tip = None
                self._vel[:] = 0.0
                self.state = NozzleState(hand_tip=hand_tip, source="none")
                self.positions = []
                self.last_info = "未找到带黄黑吸嘴的手持工具"
                return self.positions

        tip_t = (float(self._tip[0]), float(self._tip[1]))
        self.state = NozzleState(
            tip=tip_t, hand_tip=hand_tip,
            axis=(float(self._axis[0]), float(self._axis[1])),
            width=float(self._width), conf=float(conf), source=source)
        self.positions = [tip_t]
        self.last_info = (f"吸嘴口 {tip_t[0]:.0f},{tip_t[1]:.0f} 宽 {self._width:.0f}px "
                          f"置信 {conf:.2f} [{source}]")
        return self.positions


# ------------------------------------- 目标：吸尘器吸头（锁定跟踪）
class VacuumTarget(TargetProvider):
    """吸尘器吸头：黄胶带握把 + 灰色管身 + 手套锚点，锁定后用 LK 跟踪。

    为什么不用逐帧分类
    ------------------
    画线笔/手套/手臂阴影在单帧里都能做出“灰色、有厚度、更暗”的局部变化，
    逐帧阈值无法区分。吸尘器的稳定特征是**三件套同时出现**：
    紧凑的黄色胶带条 + 其下方的灰色管身 + 旁边的手套；而且它会被操作者
    从板外带进板面。这里先用三件套做候选，连续命中后锁定，再用 LK 跟踪
    黄色胶带（高对比、纹理稳定），吸嘴尖由胶带到管身的几何偏移推算。

    ``in_board`` 由调用方注入工件平面四边形（参考视图坐标）计算，
    供检测器做“吸嘴尖进入板面”的接触代理门控。
    """

    id = "vacuum_tool"
    name = "吸尘器吸头（锁定跟踪）"
    desc = ("黄胶带握把 + 灰色管身 + 手套锚点识别吸尘器，连续命中后锁定，"
            "用 LK 跟踪胶带并推算吸嘴尖；输出 tip/置信度/是否在板内。")
    params = [
        Param("band_h", "胶带色相区间", "pair", (18, 40), 0, 179, 1),
        Param("band_s_min", "胶带饱和度下限", "int", 110, 40, 255, 5),
        Param("band_v_min", "胶带亮度下限", "int", 110, 40, 255, 5),
        Param("band_area_min", "胶带最小面积(px)", "int", 80, 20, 2000, 10),
        Param("band_area_max", "胶带最大面积(px)", "int", 3000, 200, 20000, 100),
        Param("band_max_wh", "胶带最大边长(px)", "int", 90, 20, 200, 5),
        Param("band_aspect", "胶带最大长宽比", "float", 2.4, 1.0, 6.0, 0.1),
        Param("grey_s_max", "灰管饱和度上限", "int", 40, 5, 120, 5),
        Param("grey_v_lo", "灰管亮度下限", "int", 90, 20, 220, 5),
        Param("grey_v_hi", "灰管亮度上限", "int", 210, 80, 255, 5),
        Param("grey_frac_min", "胶带下方灰色占比", "float", 0.25, 0.05, 0.9, 0.01),
        Param("hand_gate_px", "胶带离手套上限(px)", "int", 180, 40, 500, 10),
        Param("tip_len", "胶带到吸嘴尖长度(px)", "int", 55, 20, 160, 5),
        Param("tip_len_min", "吸嘴尖最短延伸(px)", "int", 30, 10, 100, 5),
        Param("tip_len_max", "吸嘴尖最长延伸(px)", "int", 130, 40, 300, 5),
        Param("lock_frames", "锁定连续命中帧数", "int", 3, 1, 15, 1),
        Param("band_move_px", "胶带最小移动(px)", "float", 10.0, 2.0, 80.0, 1.0,
              help="锁定前候选胶带必须逐帧移动，静止 FPC/面板图案不算"),
        Param("lock_window_s", "锁定命中时间窗(s)", "float", 0.5, 0.1, 2.0, 0.05,
              help="候选可以短暂丢失，只要在时间窗内累计到 lock_frames 次命中就锁定"),
        Param("unlock_s", "丢失多久解锁(s)", "float", 0.5, 0.1, 3.0, 0.05),
        Param("board_margin_px", "板外允许边距(px)", "int", 100, 0, 300, 10,
              help="吸嘴在板外接近时允许的搜索边距；用于排除画面下方其它黄色连接器"),
        Param("recheck_px", "锁定复核距离(px)", "float", 80.0, 20.0, 200.0, 5.0,
              help="锁定后候选胶带必须落在跟踪位置附近，否则累计丢失"),
        Param("hose_gate_px", "软管离胶带上限(px)", "int", 260, 60, 500, 10),
        Param("hose_new_frac", "软管运动像素占比", "float", 0.08, 0.01, 0.6, 0.01,
              help="黑色软管必须相对上一帧在动，静止导轨/黑条不算"),
        Param("ema", "胶带/偏移平滑 α", "float", 0.5, 0.05, 1.0, 0.05),
        Param("max_jump_px", "单帧最大跳变(px)", "float", 140.0, 30.0, 500.0, 10.0),
        Param("lk_min_pts", "LK 最少跟踪点数", "int", 4, 2, 30, 1),
        Param("lk_err_max", "LK 最大重投影误差", "float", 30.0, 5.0, 100.0, 5.0),
        Param("half_res", "输入已是半分辨率(1=是)", "int", 1, 0, 1, 1),
        Param("mono", "黑白模式(1=是)", "int", 0, 0, 1, 1,
              help="黑白模式手套定位改用前景+亮度；黄胶带/灰管的颜色判据仍会失效，"
                   "仅在工具模式关闭时作为吸尘接触锚点"),
    ]

    def __init__(self, params=None) -> None:
        self.locked = False
        self.band: tuple | None = None       # 胶带中心（参考视图坐标）
        self.tip: tuple | None = None        # 吸嘴尖（参考视图坐标）
        self.conf = 0.0
        self.in_board = False
        self.seen_in_board_s = 0.0
        self._board: np.ndarray | None = None
        self._hits = 0
        self._last_hit_t = -1e9
        self._last_cand_band = None
        self._lost_since = -1e9
        self._last_t: float | None = None
        self._last_seen = -1e9
        self._prev_gray: np.ndarray | None = None
        self._pts: np.ndarray | None = None
        self._offset = np.zeros(2, np.float32)
        self._band_r = 20.0
        self._last_tip: np.ndarray | None = None
        self._confirmed = False
        self._prev_dark = None
        self._last_dark = None
        super().__init__(params)

    def set_board(self, poly) -> None:
        """注入工件平面四边形（参考视图坐标）。"""
        self._board = (np.asarray(poly, np.float32).reshape(-1, 2)
                       if poly is not None else None)

    def reset(self) -> None:
        super().reset()
        self.locked = False
        self.band = None
        self.tip = None
        self.conf = 0.0
        self.in_board = False
        self.seen_in_board_s = 0.0
        self._hits = 0
        self._last_hit_t = -1e9
        self._last_cand_band = None
        self._lost_since = -1e9
        self._last_t = None
        self._last_seen = -1e9
        self._prev_gray = None
        self._pts = None
        self._offset = np.zeros(2, np.float32)
        self._band_r = 20.0
        self._last_tip = None
        self._confirmed = False
        self._prev_dark = None
        self._last_dark = None
        self.last_debug = {}

    # ------------------------------------------------------------ 候选检测
    @staticmethod
    def _hand_blobs(bgr: np.ndarray, hsv: np.ndarray) -> list:
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        warm = ((h >= 15) & (h <= 35) & (s >= 28) & (s <= 80) &
                (v >= 165))
        blue = ((h >= 95) & (h <= 145) & (s >= 30) & (s <= 110) &
                (v >= 150))
        m = ((warm | blue).astype(np.uint8)) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, _lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
        out = []
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) < 150:
                continue
            out.append((float(cent[i][0]), float(cent[i][1]),
                        int(stats[i, cv2.CC_STAT_AREA])))
        return out

    def _candidate(self, bgr: np.ndarray, hsv: np.ndarray) -> dict | None:
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        h_lo, h_hi = int(self.p["band_h"][0]), int(self.p["band_h"][1])
        yellow = ((h >= h_lo) & (h <= h_hi) &
                  (s >= int(self.p["band_s_min"])) &
                  (v >= int(self.p["band_v_min"]))).astype(np.uint8) * 255
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE,
                                  np.ones((3, 3), np.uint8))
        n, _lab, stats, cent = cv2.connectedComponentsWithStats(yellow, 8)
        hands = self._hand_blobs(bgr, hsv)
        dbg = {"yellow": 0, "hand": 0, "run": 0, "cand": 0}
        self.last_debug = dbg
        if not hands:
            return None
        bx0 = by0 = bx1 = by1 = None
        margin = 0.0
        if self._board is not None:
            b = self._board
            bx0, by0 = b.min(axis=0)
            bx1, by1 = b.max(axis=0)
            margin = float(self.p["board_margin_px"])
        best = None
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < int(self.p["band_area_min"]) or area > int(self.p["band_area_max"]):
                continue
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            hh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if max(w, hh) > int(self.p["band_max_wh"]):
                continue
            if w > float(self.p["band_aspect"]) * max(1, hh):
                continue                       # 横向 FPC / 长条
            dbg["yellow"] += 1
            bx, by = float(cent[i][0]), float(cent[i][1])
            if bx0 is not None:
                if not (bx0 - margin <= bx <= bx1 + margin
                        and by0 - margin <= by <= by1 + margin):
                    continue                   # 画面下方其它黄色连接器
            # 手套锚点
            hand = None
            for hx, hy, _ha in hands:
                if hy > by + 30:
                    continue                   # 手在胶带下方 → 不是握持
                d = float(np.hypot(bx - hx, by - hy))
                if d <= float(self.p["hand_gate_px"]):
                    if hand is None or d < hand[2]:
                        hand = (hx, hy, d)
            if hand is None:
                continue
            dbg["hand"] += 1
            # 胶带下方必须是一段“窄而长”的灰色管身：
            # 面板金属/黄色 FPC 在胶带宽度范围内会变宽，不会形成窄带。
            x0 = int(max(0, bx - 2.5 * w))
            x1 = int(min(bgr.shape[1], bx + 2.5 * w))
            y0 = int(max(0, by - 0.5 * hh))
            y1 = int(min(bgr.shape[0], by + 4.0 * max(12, hh)))
            if x1 <= x0 or y1 - y0 < 20:
                continue
            gm = ((s[y0:y1, x0:x1] <= int(self.p["grey_s_max"])) &
                  (v[y0:y1, x0:x1] >= int(self.p["grey_v_lo"])) &
                  (v[y0:y1, x0:x1] <= int(self.p["grey_v_hi"])))
            lx0 = int(max(0, bx - 1.5 * w - x0))
            lx1 = int(min(x1 - x0, bx + 1.5 * w - x0))
            if lx1 <= lx0:
                continue
            sub = gm[:, lx0:lx1]
            widths = sub.sum(axis=1)
            w_lo = max(6, int(0.35 * w))
            w_hi = max(w_lo + 4, int(1.9 * w))
            rows = ((widths >= w_lo) & (widths <= w_hi)).astype(np.uint8)
            start_lo = max(0, int(by - y0) - 2)
            best_run = None
            i = start_lo
            while i < len(rows):
                if not rows[i]:
                    i += 1
                    continue
                j = i
                gap = 0
                while j < len(rows) and (rows[j] or gap < 3):
                    gap = 0 if rows[j] else gap + 1
                    j += 1
                run_end = j - gap
                if best_run is None or run_end - i > best_run[1] - best_run[0]:
                    best_run = (i, run_end)
                i = max(j, i + 1)
            if best_run is None:
                continue
            ry0, ry1 = best_run
            run_len = ry1 - ry0
            if run_len < max(18, int(0.7 * hh)):
                continue
            dbg["run"] += 1
            tail = sub[max(0, ry1 - 5):ry1 + 1, :]
            ys, xs = np.nonzero(tail)
            if len(xs) < 8:
                continue
            tipx = float(np.median(xs)) + x0 + lx0
            tipy = float(ry1) + y0
            if bx0 is not None:
                if not (bx0 - margin <= tipx <= bx1 + margin
                        and by0 - margin <= tipy <= by1 + margin):
                    continue
            gfrac = float(gm.mean())
            conf = (0.50 + 0.20 * min(1.0, run_len / 90.0) +
                    0.20 * max(0.0, 1.0 - hand[2] / max(1.0, float(self.p["hand_gate_px"]))) +
                    0.10 * min(1.0, gfrac / 0.6))
            dbg["cand"] += 1
            if best is None or conf > best["conf"]:
                best = dict(band=(bx, by), tip=(tipx, tipy),
                            conf=float(min(1.0, conf)), hand=hand,
                            band_r=max(8.0, 0.6 * max(w, hh)), gfrac=gfrac)
        return best

    # ------------------------------------------------------------ LK 跟踪
    def _init_lk(self, gray: np.ndarray, band: tuple, r: float) -> None:
        x, y = band
        x0 = int(max(0, x - r))
        y0 = int(max(0, y - r))
        x1 = int(min(gray.shape[1], x + r))
        y1 = int(min(gray.shape[0], y + r))
        if x1 - x0 < 6 or y1 - y0 < 6:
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

    # -------------------------------------------------------------- 主流程
    def update(self, bgr, hsv, gray, t: float = 0.0, deps: dict | None = None) -> list:
        dt = 0.0 if self._last_t is None else float(np.clip(t - self._last_t, 1e-3, 0.3))
        self._last_t = t
        cand = self._candidate(bgr, hsv)
        self._prev_dark = self._last_dark
        band = None
        conf = 0.0
        if self.locked:
            confirmed = False
            band = self._track(gray)
            if band is not None:
                conf = 0.7
            if cand is not None:
                if band is not None:
                    d = float(np.hypot(cand["band"][0] - band[0],
                                       cand["band"][1] - band[1]))
                    lim = float(self.p["recheck_px"])
                else:
                    lx = self._last_tip[0] if self._last_tip is not None else cand["tip"][0]
                    ly = self._last_tip[1] if self._last_tip is not None else cand["tip"][1]
                    d = float(np.hypot(cand["tip"][0] - lx, cand["tip"][1] - ly))
                    lim = float(self.p["max_jump_px"])
                if d <= lim:
                    confirmed = True
                    if band is None:
                        band = cand["band"]
                        self._init_lk(gray, band, cand["band_r"])
                        self._band_r = cand["band_r"]
                    conf = max(conf, cand["conf"])
                    dv = (np.array(cand["tip"], np.float32) -
                          np.array(cand["band"], np.float32))
                    if float(np.linalg.norm(dv)) > 5.0:
                        a = float(self.p["ema"])
                        self._offset = (1 - a) * self._offset + a * dv
            if t - self._last_seen > float(self.p["unlock_s"]):
                self.locked = False
                self._confirmed = False
                self._pts = None
                self._prev_gray = gray.copy()
                self._update_gate()
                self.positions = []
                self.last_info = f"吸尘器锁定丢失 {t - self._last_seen:.1f}s"
                return self.positions
            if band is None:
                self._prev_gray = gray.copy()
                self._update_gate()
                self.positions = []
                self.last_info = f"吸尘器锁定丢失 {t - self._last_seen:.1f}s"
                return self.positions
            if confirmed:
                self._last_seen = t
            self._confirmed = bool(confirmed)
        else:
            window = float(self.p["lock_window_s"])
            if cand is None:
                if t - self._last_hit_t > window:
                    self._hits = 0
                self._prev_gray = gray.copy()
                self._update_gate()
                self.positions = []
                self.last_info = "未找到吸尘器（黄胶带+灰管+手套）"
                return self.positions
            moving = True
            if self._last_cand_band is not None:
                moving = float(np.hypot(cand["band"][0] - self._last_cand_band[0],
                                        cand["band"][1] - self._last_cand_band[1])) \
                    >= float(self.p["band_move_px"])
            self._last_cand_band = tuple(cand["band"])
            if not moving:
                self._hits = 0
                self._prev_gray = gray.copy()
                self._update_gate()
                self.positions = []
                self.last_info = "吸尘器候选静止（非工具）"
                return self.positions
            if t - self._last_hit_t > window:
                self._hits = 1
            else:
                self._hits += 1
            self._last_hit_t = t
            band = cand["band"]
            conf = cand["conf"]
            if self._hits >= int(self.p["lock_frames"]):
                self.locked = True
                self._confirmed = True
                self._last_seen = t
                self._last_tip = np.array(cand["tip"], np.float32)
                self._offset = (self._last_tip -
                                np.array(cand["band"], np.float32)).astype(np.float32)
                self._band_r = cand["band_r"]
                self._init_lk(gray, band, cand["band_r"])
                self.band = (float(band[0]), float(band[1]))
                self.tip = (float(cand["tip"][0]), float(cand["tip"][1]))
                self.conf = float(conf)
                self._prev_gray = gray.copy()
                self._update_gate()
                self.positions = [self.tip]
                self.last_info = (f"吸尘器锁定 吸嘴尖({self.tip[0]:.0f},"
                                  f"{self.tip[1]:.0f}) 置信 {conf:.2f}")
                return self.positions
            self._prev_gray = gray.copy()
            self._update_gate()
            self.positions = []
            self.last_info = (f"吸尘器候选 {self._hits}/"
                              f"{int(self.p['lock_frames'])}")
            return self.positions

        # 已锁定：band 来自 LK
        a = float(self.p["ema"])
        if self.band is None:
            self.band = (float(band[0]), float(band[1]))
        else:
            self.band = (self.band[0] + a * (band[0] - self.band[0]),
                         self.band[1] + a * (band[1] - self.band[1]))
        tip = np.array(self.band, np.float32) + self._offset
        if self._last_tip is not None:
            jump = float(np.linalg.norm(tip - self._last_tip))
            if jump > float(self.p["max_jump_px"]):
                # 大跳变：用检测结果纠正，否则丢弃本帧
                if cand is not None:
                    tip = np.array(cand["tip"], np.float32)
                    self._offset = (tip - np.array(cand["band"], np.float32)).astype(np.float32)
                    self.band = tuple(cand["band"])
                else:
                    tip = self._last_tip.copy()
                    conf *= 0.5
        self._last_tip = tip.astype(np.float32)
        self.tip = (float(tip[0]), float(tip[1]))
        self.conf = float(conf)
        self._prev_gray = gray.copy()
        self._update_gate(dt)
        self.positions = [self.tip]
        self.last_info = (f"吸嘴尖({self.tip[0]:.0f},{self.tip[1]:.0f}) "
                          f"置信 {self.conf:.2f} 板内={int(self.in_board)} "
                          f"累计 {self.seen_in_board_s:.1f}s")
        return self.positions

    def _update_gate(self, dt: float = 0.0) -> None:
        if self.tip is None or self._board is None:
            self.in_board = False
        else:
            self.in_board = cv2.pointPolygonTest(
                self._board, (float(self.tip[0]), float(self.tip[1])), False) >= 0
        if self.locked and self._confirmed and self.in_board and dt > 0:
            self.seen_in_board_s += float(dt)


class HoseTarget(TargetProvider):
    """吸尘器软管/吸嘴：黑色波纹管 + 手套锚点 + 管端最低点。

    不使用黄色胶带（板上的 FPC/连接器也是黄色，会误锁），而是找
    “从板外/上方进入的深色大软管”，再取软管末端靠近板面的最低点。
    没有软管就没有吸尘动作，机身/手臂遮挡不会被当成吸嘴。
    """

    id = "vacuum_hose"
    name = "吸尘器软管/吸嘴"
    desc = ("深色软管连通域（板外/上方）+ 手套锚点；取管端最低点为吸嘴尖，"
            "输出 tip/置信度/是否在板内，供环探针接触门控。")
    params = [
        Param("dark_v_max", "软管亮度上限 V", "int", 110, 40, 180, 5,
              help="黑色/深灰波纹管的亮度上限"),
        Param("dark_s_max", "软管饱和度上限 S", "int", 130, 20, 255, 5),
        Param("min_area", "软管最小面积(px)", "int", 600, 100, 20000, 50),
        Param("min_height", "软管最小长度(px)", "int", 80, 20, 400, 10),
        Param("min_width", "软管最小宽度(px)", "int", 8, 2, 80, 2),
        Param("max_width", "软管最大宽度(px)", "int", 180, 20, 600, 10),
        Param("motion_thr", "软管运动阈值", "int", 10, 2, 60, 1,
              help="只保留相对上一帧在动的深色软管，静态背景/FPC 被剔除"),
        Param("hand_gate_px", "软管-手套距离上限(px)", "int", 350, 40, 800, 10),
        Param("board_margin_px", "板外允许边距(px)", "int", 80, 0, 300, 10),
        Param("tip_search_px", "吸嘴尖搜索范围(px)", "int", 140, 30, 400, 10),
        Param("lock_frames", "锁定连续命中帧数", "int", 2, 1, 10, 1),
        Param("unlock_s", "丢失多久解锁(s)", "float", 0.7, 0.1, 3.0, 0.05),
        Param("ema", "尖端平滑 α", "float", 0.5, 0.05, 1.0, 0.05),
    ]

    def __init__(self, params=None) -> None:
        self.locked = False
        self.tip: tuple | None = None
        self.conf = 0.0
        self.in_board = False
        self.seen_in_board_s = 0.0
        self.last_debug: dict = {}
        self._board = None
        self._hits = 0
        self._last_seen = -1e9
        self._last_t: float | None = None
        self._prev_gray = None
        self._hand = HandTarget()
        super().__init__(params)
        if int(self.p["mono"]):
            self._hand = HandTarget({"mono": 1, "mono_v_min": 120, "half_res": 1})

    def set_board(self, poly) -> None:
        self._board = (np.asarray(poly, np.float32).reshape(-1, 2)
                       if poly is not None else None)

    def reset(self) -> None:
        super().reset()
        self.locked = False
        self.tip = None
        self.conf = 0.0
        self.in_board = False
        self.seen_in_board_s = 0.0
        self._hits = 0
        self._last_seen = -1e9
        self._last_t = None
        self._prev_gray = None
        self.last_debug = {}
        self._hand.reset()

    def _board_mask(self, shape) -> np.ndarray | None:
        if self._board is None:
            return None
        mask = np.zeros(shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.int32(np.round(self._board))], 255)
        return mask

    def update(self, bgr, hsv, gray, t: float = 0.0, deps: dict | None = None) -> list:
        dt = 0.0 if self._last_t is None else float(np.clip(t - self._last_t, 1e-3, 0.3))
        self._last_t = t
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        hands = [(float(x), float(y), 1)
                 for x, y in self._hand.update(bgr, hsv, gray, t)]
        if not hands:
            hands = VacuumTarget._hand_blobs(bgr, hsv)
        if not hands:
            self._lost(t, "未找到手套锚点")
            return self.positions
        dark = ((v <= int(self.p["dark_v_max"])) &
                (s <= int(self.p["dark_s_max"]))).astype(np.uint8) * 255
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray.copy()
            self._lost(t, "等待软管运动")
            return self.positions
        motion = (cv2.absdiff(gray, self._prev_gray)
                  > int(self.p["motion_thr"])).astype(np.uint8) * 255
        self._prev_gray = gray.copy()
        motion = cv2.dilate(motion, np.ones((5, 5), np.uint8))
        active = cv2.bitwise_and(dark, motion)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(active, 8)
        board = self._board_mask(gray.shape)
        margin = int(self.p["board_margin_px"])
        best = None
        dbg = {"dark": 0, "near_hand": 0, "outside": 0}
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < int(self.p["min_area"]):
                continue
            x, y, w, hh = (int(stats[i, cv2.CC_STAT_LEFT]),
                           int(stats[i, cv2.CC_STAT_TOP]),
                           int(stats[i, cv2.CC_STAT_WIDTH]),
                           int(stats[i, cv2.CC_STAT_HEIGHT]))
            if hh < int(self.p["min_height"]):
                continue
            if w < int(self.p["min_width"]) or w > int(self.p["max_width"]):
                continue
            dbg["dark"] += 1
            comp = lab[y:y + hh, x:x + w] == i
            if board is not None:
                outside = board[y:y + hh, x:x + w] == 0
                out_frac = float((comp & outside).sum() / max(1, area))
            else:
                out_frac = 1.0
            if out_frac < 0.10:
                continue
            dbg["outside"] += 1
            cx, cy = float(cent[i][0]), float(cent[i][1])
            dmin = min(float(np.hypot(cx - hx, cy - hy))
                       for hx, hy, _a in hands)
            if dmin > float(self.p["hand_gate_px"]):
                continue
            dbg["near_hand"] += 1
            score = (min(1.0, area / 4000.0) * 0.35
                     + min(1.0, hh / 260.0) * 0.30
                     + min(1.0, out_frac / 0.35) * 0.20
                     + max(0.0, 1.0 - dmin / max(1.0, float(self.p["hand_gate_px"]))) * 0.15)
            if best is None or score > best[0]:
                ys, xs = np.nonzero(comp)
                # 管端最低点；取最低 5% 的中位 x，避免单个噪声像素
                ymax = int(ys.max())
                sel = ys >= ymax - max(1, int(0.05 * hh))
                tx = float(np.median(xs[sel])) + x
                ty = float(ymax) + y
                best = (score, (tx, ty), area, out_frac, dmin)
        self.last_debug = dbg
        if best is None:
            self._lost(t, "未找到黑色软管")
            return self.positions
        score, tip, area, out_frac, dmin = best
        if self.tip is not None:
            a = float(self.p["ema"])
            tip = (a * tip[0] + (1 - a) * self.tip[0],
                   a * tip[1] + (1 - a) * self.tip[1])
        self.tip = tip
        self.conf = float(min(1.0, score))
        self._hits = self._hits + 1 if t - self._last_seen < 0.5 else 1
        self._last_seen = t
        if self._hits >= int(self.p["lock_frames"]):
            self.locked = True
        if self._board is not None:
            self.in_board = cv2.pointPolygonTest(
                self._board, (float(tip[0]), float(tip[1])), False) >= 0
        else:
            self.in_board = True
        if self.locked and self.in_board and dt > 0:
            self.seen_in_board_s += float(dt)
        self.positions = [tip] if self.locked else []
        self.last_info = (f"软管 area={area} outside={out_frac:.2f} "
                          f"hand={dmin:.0f} conf={self.conf:.2f} "
                          f"in_board={self.in_board}")
        return self.positions

    def _lost(self, t: float, reason: str) -> None:
        if t - self._last_seen > float(self.p["unlock_s"]):
            self.locked = False
            self.tip = None
            self.conf = 0.0
            self.in_board = False
            self._hits = 0
            self.positions = []
            self.last_info = reason


# --------------------------------------------------------------------- 注册表
TARGETS = {
    HandTarget.id: HandTarget,
    ApplicatorTarget.id: ApplicatorTarget,
    RodToolTarget.id: RodToolTarget,
    NozzleTarget.id: NozzleTarget,
    VacuumTarget.id: VacuumTarget,
    HoseTarget.id: HoseTarget,
}


def target_choices() -> list:
    return [(t.id, t.name) for t in TARGETS.values()]


def make_target(tid: str, params: dict | None = None) -> TargetProvider:
    if tid not in TARGETS:
        raise KeyError(f"未注册的目标定位: {tid}（可选：{list(TARGETS)}）")
    return TARGETS[tid](params)


def describe_all() -> str:
    out = []
    for t in TARGETS.values():
        names = "，".join(f"{p.label}={p.default}" for p in t.params)
        out.append(f"[{t.id}] {t.name}\n    {t.desc}\n    参数: {names}")
    return "\n".join(out)


if __name__ == "__main__":
    print(describe_all())

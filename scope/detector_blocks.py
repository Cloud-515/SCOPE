"""检测积木（Detector Blocks）：把「怎么检测」封装成可下拉选择的模块。

设计目标
--------
使用者**不需要写代码**：在配置台里为每个区域组从下拉框选择一枚积木、填几个阈值即可。
每枚积木自带：中文名、说明、参数表（含中文标签 / 范围 / 默认值）与实现。

统一接口
--------
    block = make_block('black_line', regions, params)
    block.reset()
    block.update(ctx)                   # 每帧调用一次，内部按区域批量计算
    block.value(region_id) -> float     # 当前度量（0~1）
    block.reached(region_id) -> bool    # 是否已判定达成（可带迟滞 / 锁定）
    block.describe(region_id) -> str    # 面板与证据链用的文字说明

``ctx`` 提供矫正后的图像、各区域在矫正图中的矩形、时间等。
"""
from __future__ import annotations

import inspect
import os
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from .detectors import WeldMarkDetector


# --------------------------------------------------------------------- 上下文
@dataclass
class DetectContext:
    """一帧的检测上下文。

    * ``bgr/hsv/gray``     —— 工件平面矫正图（正视图），区域判定在这里做
    * ``ref_bgr/ref_hsv/ref_gray`` —— 稳像后的参考视图；**手、吸尘器这类不在工件
      平面上的物体必须在这里定位**（在矫正图里会被投影拉花），再经 ``ref_to_rect`` 换算
    * ``targets``          —— 目标位置，键为定位器 id，值为矫正图坐标下的点列表
    """

    bgr: np.ndarray
    hsv: np.ndarray
    gray: np.ndarray
    t: float = 0.0
    rects: dict = field(default_factory=dict)     # region_id -> (x, y, w, h)
    regions: dict = field(default_factory=dict)   # region_id -> Region
    rects_ref: dict = field(default_factory=dict)  # region_id -> 稳像参考视图里的矩形
    group_of: dict = field(default_factory=dict)  # region_id -> group_id
    targets: dict = field(default_factory=dict)   # name -> [(x, y), ...] 矫正图坐标
    targets_ref: dict = field(default_factory=dict)  # name -> [(x, y), ...] 参考视图坐标
    ref_scale: float = 1.0                        # 参考视图相对原图的比例
    ref_bgr: np.ndarray | None = None
    ref_hsv: np.ndarray | None = None
    ref_gray: np.ndarray | None = None
    H_ref_to_rect: np.ndarray | None = None       # 参考视图坐标 -> 矫正图坐标
    H_rect_to_ref: np.ndarray | None = None

    # ------------------------------------------------------------ 坐标换算
    def ref_to_rect_pts(self, pts):
        if not pts:
            return []
        if self.H_ref_to_rect is None:
            return [tuple(map(float, p)) for p in pts]
        arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(arr, self.H_ref_to_rect).reshape(-1, 2)
        return [(float(x), float(y)) for x, y in out]

    def rect_to_ref_pts(self, pts):
        if not pts:
            return []
        if self.H_rect_to_ref is None:
            return [tuple(map(float, p)) for p in pts]
        arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(arr, self.H_rect_to_ref).reshape(-1, 2)
        return [(float(x), float(y)) for x, y in out]


def _crop(img: np.ndarray, rect, shrink: int = 0):
    x, y, w, h = rect
    x += shrink
    y += shrink
    w -= 2 * shrink
    h -= 2 * shrink
    if w <= 0 or h <= 0:
        return None
    ih, iw = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(iw, x + w), min(ih, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = img[y0:y1, x0:x1]
    return patch if patch.size else None


# --------------------------------------------------------------------- 参数描述
@dataclass
class Param:
    key: str
    label: str
    kind: str = "float"          # float | int | bool | choice
    default: Any = 0.0
    lo: float = 0.0
    hi: float = 1.0
    step: float = 0.01
    choices: list = field(default_factory=list)
    help: str = ""


# --------------------------------------------------------------------- 基类
class Block:
    """检测积木基类。"""

    id = "base"
    name = "基础积木"
    desc = "（未实现）"
    params: list = []
    needs_targets: list = []      # 该积木需要哪些目标定位（供运行时按需执行）

    def __init__(self, regions: list, params: dict | None = None) -> None:
        self.regions = regions
        self.p = {pa.key: pa.default for pa in self.params}
        if params:
            self.p.update({k: v for k, v in params.items() if k in self.p})

    def reset(self) -> None:
        pass

    def update(self, ctx: DetectContext) -> None:
        raise NotImplementedError

    def value(self, region_id: str) -> float:
        return 0.0

    def reached(self, region_id: str) -> bool:
        return False

    def describe(self, region_id: str) -> str:
        return ""

    def _idx(self, region_id: str):
        for i, r in enumerate(self.regions):
            if r.id == region_id:
                return i
        return None

    @classmethod
    def schema(cls) -> dict:
        return {"id": cls.id, "name": cls.name, "desc": cls.desc,
                "params": [pa.__dict__ for pa in cls.params]}


# --------------------------------------------------------- 积木1：黑色细线（笔迹）
class BlackLineBlock(Block):
    """焊环画线判据（v2）：基线差分 + 线形过滤 + 先接触后持续。

    实现直接复用 :class:`scope.detectors.WeldMarkDetector`：把配置台里
    区域的轴对齐 bbox 当成环的四边形，用同一套 v2 状态机，避免主程序
    与配置台两套逻辑分叉。
    """

    id = "black_line"
    name = "黑色细线（笔迹）"
    desc = ("检测区域内是否出现明显的黑色细线，用于判断焊环是否已画线。"
            "v2：基线差分、焊盘掩膜、先接触后持续、抗反光。")
    params = [
        Param("blackhat_kernel", "黑帽核尺寸（保留兼容）", "int", 13, 5, 31, 2),
        Param("blackhat_thresh", "黑帽阈值（保留兼容）", "int", 45, 10, 120, 1),
        Param("abs_min", "灵敏度下限（保留兼容）", "float", 0.028, 0.005, 0.2, 0.002),
        Param("confirm", "连续确认帧数（保留兼容）", "int", 10, 1, 60, 1),
        Param("occlusion_ratio", "遮挡保护比（保留兼容）", "float", 0.65, 0.2, 0.95, 0.05),
        Param("min_history", "基线样本数（保留兼容）", "int", 30, 5, 200, 5),
        Param("pad_v_min", "焊盘亮度下限 V", "int", 150, 60, 220, 1),
        Param("diff_thr", "基线差分阈值", "float", 26.0, 10.0, 80.0, 1.0),
        Param("line_len_min", "线最短长度", "int", 3, 2, 40, 1),
        Param("line_w_max", "线最大宽度", "float", 7.0, 2.0, 12.0, 0.5),
        Param("line_area_min", "线最小面积", "int", 5, 2, 60, 1),
        Param("contact_dark", "接触暗占比", "float", 0.14, 0.03, 0.5, 0.01),
        Param("verify_s", "接触后验证时长", "float", 0.6, 0.2, 5.0, 0.1),
        Param("quiet_s", "接触后静默时长", "float", 0.25, 0.0, 3.0, 0.05),
        Param("persist_frames", "持续帧数", "int", 5, 2, 30, 1),
        Param("evid_min", "线证据占比下限", "float", 0.0015, 0.0005, 0.1, 0.0005),
        Param("ink_ratio", "墨迹相对亮度上限", "float", 0.8, 0.2, 0.9, 0.05),
        Param("ink_abs_max", "墨迹绝对亮度上限", "int", 160, 40, 200, 5),
        Param("pad_align", "焊盘质心对齐", "int", 1, 0, 1, 1),
        Param("ecc_align", "ECC 对齐", "int", 1, 0, 1, 1),
    ]

    def __init__(self, regions, params=None) -> None:
        super().__init__(regions, params)
        self.reset()

    def reset(self) -> None:
        n = len(self.regions)
        self._val = [0.0] * n
        self._done = [False] * n
        self._state_text = ["idle"] * n
        self._wd = None
        self._wd_key = None

    def update(self, ctx: DetectContext) -> None:
        rects = []
        rings = []
        for i, r in enumerate(self.regions):
            rect = ctx.rects.get(r.id)
            if rect is None or rect[2] <= 1 or rect[3] <= 1:
                rect = (0, 0, 1, 1)
            x, y, w, h = rect
            rects.append(tuple(rect))
            rings.append(SimpleNamespace(
                name=r.id,
                quad=np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]),
                extra={"row": i // 13, "col": i % 13},
            ))
        key = tuple(rects)
        if self._wd is None or self._wd_key != key:
            fake = SimpleNamespace(
                rect_size=(ctx.gray.shape[1], ctx.gray.shape[0]),
                H_board=np.eye(3, dtype=np.float32),
                rings=rings, ring_rects=rects,
                ring_rows=max(1, (len(rings) + 12) // 13), ring_cols=13,
            )
            names = set(inspect.signature(WeldMarkDetector).parameters)
            kwargs = {k: v for k, v in self.p.items() if k in names}
            self._wd = WeldMarkDetector(fake, **kwargs)
            self._wd_key = key
        self._wd.update(ctx.bgr, t=ctx.t, gray=ctx.gray, hsv=ctx.hsv, active=True)
        for i, st in enumerate(self._wd.states):
            if i >= len(self._val):
                break
            self._val[i] = float(st.line_ratio)
            self._done[i] = bool(st.marked)
            self._state_text[i] = str(st.state)

    def value(self, region_id: str) -> float:
        i = self._idx(region_id)
        return self._val[i] if i is not None else 0.0

    def reached(self, region_id: str) -> bool:
        i = self._idx(region_id)
        return bool(self._done[i]) if i is not None else False

    def describe(self, region_id: str) -> str:
        i = self._idx(region_id)
        if i is None:
            return ""
        tag = {"marked": "已画线", "contact": "接触中", "verify": "验证中"}.get(
            self._state_text[i], "未画线")
        return f"{tag}，线证据 {self._val[i]:.3f}"


# ------------------------------------------------------- 积木2：亮金属块
class BrightBlock(Block):
    """区域内亮且低饱和（金属感）像素占比，用于判有 / 无。"""

    id = "bright_block"
    name = "亮金属块占比"
    desc = "统计区域内亮且低饱和（金属感）像素占比，可判有 / 无。适合螺丝头、垫片、铁片。"
    params = [
        Param("v_min", "亮度下限 V", "int", 150, 60, 255, 5),
        Param("s_max", "饱和度上限 S", "int", 80, 10, 255, 5),
        Param("on", "判定为有的占比", "float", 0.45, 0.05, 0.95, 0.05),
        Param("off", "判定为无的占比", "float", 0.25, 0.0, 0.9, 0.05),
        Param("shrink", "边缘内缩（像素）", "int", 2, 0, 30, 1),
    ]

    def __init__(self, regions, params=None) -> None:
        super().__init__(regions, params)
        self.reset()

    def reset(self) -> None:
        self._val = [0.0] * len(self.regions)
        self._present = [False] * len(self.regions)

    def update(self, ctx: DetectContext) -> None:
        m = ((ctx.hsv[:, :, 2] > int(self.p["v_min"])) &
             (ctx.hsv[:, :, 1] < int(self.p["s_max"]))).astype(np.uint8)
        for i, r in enumerate(self.regions):
            rect = ctx.rects.get(r.id)
            if rect is None:
                continue
            sub = _crop(m, rect, int(self.p["shrink"]))
            if sub is None:
                continue
            v = float(sub.mean())
            self._val[i] = v
            if v >= float(self.p["on"]):
                self._present[i] = True
            elif v <= float(self.p["off"]):
                self._present[i] = False

    def value(self, region_id: str) -> float:
        i = self._idx(region_id)
        return self._val[i] if i is not None else 0.0

    def reached(self, region_id: str) -> bool:
        i = self._idx(region_id)
        return bool(self._present[i]) if i is not None else False

    def describe(self, region_id: str) -> str:
        i = self._idx(region_id)
        if i is None:
            return ""
        state = "有金属块" if self._present[i] else "无金属块"
        return f"{state}，占比 {self._val[i]:.2f}"


# ------------------------------------------------------------- 积木3：指定颜色
class ColorBlock(Block):
    """区域内指定颜色的占比（HSV 范围可交互取色）。"""

    id = "color"
    name = "指定颜色占比"
    desc = "统计区域内落在指定 HSV 区间的像素占比。配置台里可用鼠标在画面上取色。"
    params = [
        Param("h_lo", "色相下限 H", "int", 35, 0, 179, 1),
        Param("h_hi", "色相上限 H", "int", 95, 0, 179, 1),
        Param("s_min", "饱和度下限 S", "int", 80, 0, 255, 5),
        Param("v_min", "亮度下限 V", "int", 70, 0, 255, 5),
        Param("on", "判定达标的占比", "float", 0.05, 0.001, 1.0, 0.005),
    ]

    def __init__(self, regions, params=None) -> None:
        super().__init__(regions, params)
        self.reset()

    def reset(self) -> None:
        self._val = [0.0] * len(self.regions)

    def update(self, ctx: DetectContext) -> None:
        lo = np.array([int(self.p["h_lo"]), int(self.p["s_min"]), int(self.p["v_min"])])
        hi = np.array([int(self.p["h_hi"]), 255, 255])
        m = cv2.inRange(ctx.hsv, lo, hi)
        for i, r in enumerate(self.regions):
            rect = ctx.rects.get(r.id)
            if rect is None:
                continue
            sub = _crop(m, rect, 2)
            if sub is None:
                continue
            self._val[i] = float((sub > 0).mean())

    def value(self, region_id: str) -> float:
        i = self._idx(region_id)
        return self._val[i] if i is not None else 0.0

    def reached(self, region_id: str) -> bool:
        i = self._idx(region_id)
        return bool(i is not None and self._val[i] >= float(self.p["on"]))

    def describe(self, region_id: str) -> str:
        return f"颜色占比 {self.value(region_id):.3f}"


# --------------------------------------------------- 积木4：相对基线的持续变化
class ChangeBlock(Block):
    """区域外观相对起始基线的持续变化（撕膜、擦拭、拆除后露出的新表面）。"""

    id = "change"
    name = "相对基线的持续变化"
    desc = ("与起始若干帧建立的外观基线比较，统计持续变化的横向分格比例。"
            "适合撕贴纸 / 擦拭 / 拆除类动作，能自动扣除整体曝光漂移。")
    params = [
        Param("diff_need", "变化强度阈值", "float", 45.0, 5, 120, 5),
        Param("cell_hot", "单格变化像素占比", "float", 0.12, 0.01, 0.9, 0.01),
        Param("confirm", "持续帧数", "int", 15, 1, 120, 1),
        Param("cells", "横向分格数", "int", 40, 4, 120, 1),
        Param("base_frames", "基线采集帧数", "int", 30, 5, 200, 5),
    ]

    def __init__(self, regions, params=None) -> None:
        super().__init__(regions, params)
        self.reset()

    def reset(self) -> None:
        n = len(self.regions)
        self._base: list = [None] * n
        self._acc: list = [[] for _ in range(n)]
        self._count = [np.zeros(int(self.p["cells"]), np.int32) for _ in range(n)]
        self._val = [0.0] * n

    def _norm_patch(self, patch: np.ndarray) -> np.ndarray:
        """把补丁归一化到固定尺寸：几何微调（如边角贴合）不会破坏基线比较。"""
        size = getattr(self, "_canon_size", None)
        if size is None:
            h, w = patch.shape[:2]
            size = (64, 48) if w >= h else (48, 64)
            self._canon_size = size
        return cv2.resize(patch, size, interpolation=cv2.INTER_AREA)

    def update(self, ctx: DetectContext) -> None:
        cells = int(self.p["cells"])
        for i, r in enumerate(self.regions):
            rect = ctx.rects.get(r.id)
            if rect is None:
                continue
            patch = _crop(ctx.gray, rect, 2)
            if patch is None or patch.size < 64:
                continue
            patch = self._norm_patch(patch)
            if self._base[i] is None or len(self._acc[i]) < int(self.p["base_frames"]):
                if self._acc[i] and self._acc[i][-1].shape != patch.shape:
                    self._acc[i] = []
                self._acc[i].append(patch.astype(np.float32))
                if len(self._acc[i]) >= int(self.p["base_frames"]):
                    self._base[i] = np.median(np.stack(self._acc[i]), axis=0)
                    self._acc[i] = []
                continue
            if self._count[i].size != cells:
                self._count[i] = np.zeros(cells, np.int32)
            base = self._base[i]
            if base.shape != patch.shape:
                self._base[i] = patch.astype(np.float32)
                continue
            d = np.abs(patch.astype(np.float32) - base)
            drift = float(np.median(d))
            changed = (d - drift) > float(self.p["diff_need"])
            w = changed.shape[1]
            edges = np.linspace(0, w, cells + 1).astype(int)
            frac = np.array([changed[:, edges[k]:edges[k + 1]].mean()
                             if edges[k + 1] > edges[k] else 0.0 for k in range(cells)])
            hot = frac > float(self.p["cell_hot"])
            self._count[i] = np.where(hot, self._count[i] + 1,
                                      np.clip(self._count[i] - 1, 0, None))
            self._val[i] = float((self._count[i] >= int(self.p["confirm"])).mean())

    def value(self, region_id: str) -> float:
        i = self._idx(region_id)
        return self._val[i] if i is not None else 0.0

    def reached(self, region_id: str) -> bool:
        return self.value(region_id) >= 0.5

    def describe(self, region_id: str) -> str:
        return f"变化覆盖 {self.value(region_id) * 100:.0f}%"


# ------------------------------------------------------- 积木5：运动覆盖
class MotionBlock(Block):
    """区域内持续出现运动的比例：适合吸尘清灰、扫掠刮拉。"""

    id = "motion"
    name = "运动覆盖（吸尘 / 扫掠）"
    desc = ("用背景差分检测运动，统计区域内持续运动的分格比例。"
            "整幅运动过大（手整体扫过）时自动跳过该帧，抗抖动。")
    params = [
        Param("var_threshold", "背景差分灵敏度", "int", 64, 8, 200, 4),
        Param("learn_rate", "背景学习率", "float", 0.02, 0.001, 0.5, 0.001),
        Param("cell_hot", "单格运动占比", "float", 0.25, 0.02, 0.95, 0.01),
        Param("confirm", "持续帧数", "int", 15, 1, 200, 1),
        Param("cells", "分格数", "int", 24, 2, 60, 1),
        Param("global_limit", "整体运动上限", "float", 0.40, 0.05, 1.0, 0.05),
        Param("on", "判定达标的覆盖比例", "float", 0.5, 0.05, 1.0, 0.05),
    ]

    def __init__(self, regions, params=None) -> None:
        super().__init__(regions, params)
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=int(self.p["var_threshold"]), detectShadows=False)
        self.reset()

    def reset(self) -> None:
        n = len(self.regions)
        cells = int(self.p["cells"])
        self._count = [np.zeros(cells, np.int32) for _ in range(n)]
        self._val = [0.0] * n
        self.last_fg_ratio = 0.0

    def update(self, ctx: DetectContext) -> None:
        fg = self._bg.apply(ctx.bgr, learningRate=float(self.p["learn_rate"]))
        fg = cv2.dilate(fg, np.ones((3, 3), np.uint8))
        self.last_fg_ratio = float((fg > 60).mean())
        skip = self.last_fg_ratio > float(self.p["global_limit"])
        cells = int(self.p["cells"])
        for i, r in enumerate(self.regions):
            rect = ctx.rects.get(r.id)
            if rect is None:
                continue
            patch = _crop(fg, rect, 2)
            if patch is None:
                continue
            if self._count[i].size != cells:
                self._count[i] = np.zeros(cells, np.int32)
            hot = (patch > 60).astype(np.float32)
            w = hot.shape[1]
            edges = np.linspace(0, w, cells + 1).astype(int)
            frac = np.array([hot[:, edges[k]:edges[k + 1]].mean()
                             if edges[k + 1] > edges[k] else 0.0 for k in range(cells)])
            if skip:
                self._count[i] = np.clip(self._count[i] - 1, 0, None)
            else:
                self._count[i] = np.where(frac >= float(self.p["cell_hot"]),
                                          self._count[i] + 1,
                                          np.clip(self._count[i] - 1, 0, None))
            self._val[i] = float((self._count[i] >= int(self.p["confirm"])).mean())

    def value(self, region_id: str) -> float:
        i = self._idx(region_id)
        return self._val[i] if i is not None else 0.0

    def reached(self, region_id: str) -> bool:
        return self.value(region_id) >= float(self.p["on"])

    def describe(self, region_id: str) -> str:
        return f"运动覆盖 {self.value(region_id) * 100:.0f}%"


# ------------------------------------------------------- 积木6：遮挡（接触证据）
class OcclusionBlock(Block):
    """区域内出现遮挡（手 / 工具压住）——提供有人接触过该区域的证据。"""

    id = "occlusion"
    name = "遮挡（接触证据）"
    desc = ("检测区域是否被手或工具遮挡（中位亮度显著下降）。"
            "为工步确认提供有人接触过该区域的证据，也可统计接触次数。")
    params = [
        Param("dark_ratio", "亮度下降比例", "float", 0.65, 0.2, 0.95, 0.05,
              help="中位亮度低于基线的该比例即视为遮挡"),
        Param("base_frames", "基线采集帧数", "int", 30, 5, 200, 5),
        Param("min_frames", "最短遮挡帧数", "int", 3, 1, 60, 1),
    ]

    def __init__(self, regions, params=None) -> None:
        super().__init__(regions, params)
        self.reset()

    def reset(self) -> None:
        n = len(self.regions)
        self._acc: list = [[] for _ in range(n)]
        self._base: list = [None] * n
        self._occ_frames = [0] * n
        self._events = [0] * n
        self._val = [0.0] * n

    def update(self, ctx: DetectContext) -> None:
        for i, r in enumerate(self.regions):
            rect = ctx.rects.get(r.id)
            if rect is None:
                continue
            patch = _crop(ctx.gray, rect, 2)
            if patch is None:
                continue
            med = float(np.median(patch))
            if self._base[i] is None:
                self._acc[i].append(med)
                if len(self._acc[i]) >= int(self.p["base_frames"]):
                    self._base[i] = float(np.median(self._acc[i]))
                continue
            occ = med < self._base[i] * float(self.p["dark_ratio"])
            if occ:
                self._occ_frames[i] += 1
                if self._occ_frames[i] == int(self.p["min_frames"]):
                    self._events[i] += 1
            else:
                self._occ_frames[i] = 0
            self._val[i] = float(min(1.0, self._occ_frames[i] / 10.0))

    def value(self, region_id: str) -> float:
        i = self._idx(region_id)
        return self._val[i] if i is not None else 0.0

    def reached(self, region_id: str) -> bool:
        i = self._idx(region_id)
        return bool(i is not None and self._events[i] > 0)

    def describe(self, region_id: str) -> str:
        i = self._idx(region_id)
        if i is None:
            return ""
        now = "遮挡中" if self._occ_frames[i] else "未遮挡"
        return f"接触 {self._events[i]} 次（当前{now}）"


# ------------------------------------------------- 积木7：关卡序列（扫掠通过）
class CheckpointBlock(Block):
    """把区域沿长边等分为若干「关卡」，要求目标依次（或逐一）通过。

    对应工序：用塑料尺 / 手沿电池包长边刮拉、擦拭、除尘等"必须整条走完"的动作。

    判定来源可三选一（由 ``source`` 参数决定）：
    * ``hand``       —— 使用手部定位（需在配置里启用手部目标定位）
    * ``applicator`` —— 使用涂抹器末端定位
    * ``motion``     —— 使用运动前景（无需目标定位，最省但会把袖子/工具一起算进去）
    """

    id = "checkpoint"
    name = "关卡序列（按距离等分通过）"
    desc = ("把区域沿长边等分成若干关卡，要求目标逐关通过；可选要求顺序单调，"
            "防止来回乱扫也算通过。适合『沿长边刮拉/擦拭必须走完』这类工步。")
    params = [
        Param("source", "判定来源", "choice", "motion", 0, 0, 0,
              choices=["motion", "hand", "applicator"],
              help="hand/applicator 需在『目标定位』里启用对应定位器"),
        Param("gates", "关卡数量", "int", 8, 2, 40, 1),
        Param("axis", "等分方向", "choice", "auto", 0, 0, 0,
              choices=["auto", "horizontal", "vertical"],
              help="auto = 按区域长边方向等分"),
        Param("band", "关卡轴向容差(占关宽比例)", "float", 0.7, 0.1, 1.0, 0.05,
              help="目标在关卡内该比例范围内即算通过（0.7=整关的中间 70%）"),
        Param("perp_margin", "垂直方向容差(像素)", "int", 120, 10, 600, 10,
              help="手/吸头悬在工件上方时会产生视差，垂直方向放宽到这里"),
        Param("require_order", "要求按顺序推进(1=是)", "int", 1, 0, 1, 1,
              help="通过集必须始终是连续的一段，防止跳着乱扫"),
        Param("motion_hot", "运动源单格阈值", "float", 0.15, 0.02, 0.95, 0.01),
        Param("confirm", "单关确认帧数", "int", 2, 1, 30, 1),
        Param("needs", "需要命中多少关(0=全部)", "int", 0, 0, 40, 1),
    ]

    def __init__(self, regions, params=None) -> None:
        super().__init__(regions, params)
        self._bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=64,
                                                      detectShadows=False)
        self.reset()

    def reset(self) -> None:
        n = len(self.regions)
        g = int(self.p["gates"])
        self._hit = [np.zeros(g, np.int32) for _ in range(n)]
        self._passed = [np.zeros(g, bool) for _ in range(n)]
        self._order_ok = [True] * n
        self._last_gate: list = [None] * n
        self._val = [0.0] * n
        self._done = [False] * n

    # ------------------------------------------------------------ 几何辅助
    def _axis_layout(self, region, gates: int, space: str = "rect", ctx=None):
        """返回 (起点, 单位方向, 关宽, 主轴长度, (宽, 高))。

        ``space='rect'`` 用矫正图坐标（区域矩形），``space='ref'`` 用参考视图坐标
        （区域点 × 缩放）——手 / 吸头悬在工件上方，必须在参考视图里做几何。
        """
        if space == "ref" and ctx is not None:
            s = ctx.ref_scale
            p = np.array(region.points, dtype=np.float32) * s
        else:
            p = np.array(region.points, dtype=np.float32)
        x0, y0 = p.min(axis=0)
        x1, y1 = p.max(axis=0)
        mode = str(self.p["axis"])
        if mode == "horizontal":
            horizontal = True
        elif mode == "vertical":
            horizontal = False
        else:
            horizontal = (x1 - x0) >= (y1 - y0)
        if horizontal:
            return (x0, y0), (1.0, 0.0), (x1 - x0) / gates, (x1 - x0, y1 - y0)
        return (x0, y0), (0.0, 1.0), (y1 - y0) / gates, (x1 - x0, y1 - y0)

    def gate_boxes(self, region, rect_size=None, space: str = "ref", scale: float = 1.0):
        """返回每个关卡的矩形（参考视图坐标），供叠加显示。"""
        gates = int(self.p["gates"])
        p = np.array(region.points, dtype=np.float32) * scale
        x0, y0 = p.min(axis=0)
        x1, y1 = p.max(axis=0)
        mode = str(self.p["axis"])
        horizontal = (mode == "horizontal") or (mode == "auto" and (x1 - x0) >= (y1 - y0))
        boxes = []
        if horizontal:
            w = (x1 - x0) / gates
            for k in range(gates):
                boxes.append((x0 + k * w, y0, w, y1 - y0))
        else:
            h = (y1 - y0) / gates
            for k in range(gates):
                boxes.append((x0, y0 + k * h, x1 - x0, h))
        return boxes

    # --------------------------------------------------------------- 更新
    def update(self, ctx: DetectContext) -> None:
        gates = int(self.p["gates"])
        source = str(self.p["source"])
        use_target = source in ("hand", "applicator")
        fg = None
        if not use_target:
            fg = self._bg.apply(ctx.bgr, learningRate=0.02)
            fg = cv2.dilate(fg, np.ones((3, 3), np.uint8))
        pts_all = list((ctx.targets_ref if use_target else {}).get(source, []))

        for i, r in enumerate(self.regions):
            if self._hit[i].size != gates:
                self._hit[i] = np.zeros(gates, np.int32)
                self._passed[i] = np.zeros(gates, bool)
            if use_target:
                # 手 / 吸头悬在工件上方 → 在参考视图坐标系里做几何
                origin, d, w_size, (rw, rh) = self._axis_layout(r, gates, "ref", ctx)
                bx0, by0 = np.array(r.points, dtype=np.float32).min(axis=0) * ctx.ref_scale
                bw = rw
                bh = rh
            else:
                box = ctx.rects.get(r.id)
                if box is None:
                    continue
                origin, d, w_size, (rw, rh) = self._axis_layout(r, gates, "rect", ctx)
                bx0, by0, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if w_size <= 0:
                continue
            horizontal = abs(d[0]) > 0.5
            hot_gate = np.zeros(gates, bool)
            if not use_target:
                patch = _crop(fg, (int(bx0), int(by0), int(bw), int(bh)), 2)
                if patch is None:
                    continue
                hot = (patch > 60).astype(np.float32)
                for k in range(gates):
                    a = int(k * (hot.shape[1] if horizontal else hot.shape[0]) / gates)
                    b = int((k + 1) * (hot.shape[1] if horizontal else hot.shape[0]) / gates)
                    seg = hot[:, a:b] if horizontal else hot[a:b, :]
                    occ = float(seg.mean()) if seg.size else 0.0
                    if occ >= float(self.p["motion_hot"]):
                        hot_gate[k] = True
            else:
                band = float(self.p["band"])
                perp = float(self.p["perp_margin"])
                for (px, py) in pts_all:
                    if horizontal:
                        axial, perp_d, a0, a1 = px, py, bx0, bx0 + bw
                        p_lo, p_hi = by0 - perp, by0 + bh + perp
                    else:
                        axial, perp_d, a0, a1 = py, px, by0, by0 + bh
                        p_lo, p_hi = bx0 - perp, bx0 + bw + perp
                    if not (a0 - 8 <= axial <= a1 + 8 and p_lo <= perp_d <= p_hi):
                        continue
                    frac = ((axial - origin[0]) if horizontal else (axial - origin[1])) / \
                        max(1e-6, w_size)
                    if frac < 0 or frac >= gates:
                        continue
                    k = int(frac)
                    if abs((frac - k) - 0.5) <= band / 2.0:
                        hot_gate[k] = True

            self._hit[i] = np.where(hot_gate, self._hit[i] + 1,
                                    np.clip(self._hit[i] - 1, 0, None))
            self._passed[i] |= self._hit[i] >= int(self.p["confirm"])
            # 顺序约束：已通过的关卡必须始终连成一段（全通过时必然连续）
            if int(self.p["require_order"]):
                idxs = np.where(self._passed[i])[0]
                self._order_ok[i] = bool(len(idxs) <= 1 or
                                         (idxs[-1] - idxs[0] + 1 == len(idxs)))

            need = int(self.p["needs"]) or gates
            got = int(self._passed[i].sum())
            self._val[i] = got / max(1, gates)
            self._done[i] = got >= need and (self._order_ok[i] or not int(self.p["require_order"]))

    # --------------------------------------------------------------- 输出
    def value(self, region_id: str) -> float:
        i = self._idx(region_id)
        return self._val[i] if i is not None else 0.0

    def reached(self, region_id: str) -> bool:
        i = self._idx(region_id)
        return bool(self._done[i]) if i is not None else False

    def describe(self, region_id: str) -> str:
        i = self._idx(region_id)
        if i is None:
            return ""
        got = int(self._passed[i].sum())
        gates = int(self.p["gates"])
        extra = "" if self._order_ok[i] else "（顺序异常）"
        return f"通过 {got}/{gates} 关{extra}"

    def passed_map(self, region_id: str):
        i = self._idx(region_id)
        return None if i is None else self._passed[i]

    def targets_needed(self) -> list:
        src = str(self.p["source"])
        return [src] if src in ("hand", "applicator", "rod_tool") else []


# --------------------------------------------- 积木8：涂抹器圆盘热力图（吸尘/擦拭）
class ApplicatorHeatBlock(Block):
    """以「涂抹器末端」为圆心刷热力，统计覆盖了区域的多少。

    对应工序：吸尘器清灰、擦拭涂覆等"工具前端扫过即算处理"的动作。

    实现要点：涂抹器悬在工件上方，**在稳像参考视图坐标系里刷热力**，
    区域多边形也换算到同一坐标系，这样圆心与区域是同一套几何；
    覆盖率 = 区域多边形内"被圆盘覆盖过"的面积比例。
    """

    id = "applicator_heat"
    name = "涂抹器热力图覆盖"
    desc = ("以涂抹器末端为圆心、按设定半径刷热力，统计区域被覆盖的比例。"
            "比『运动覆盖』更准：只认工具前端扫过的地方，不会把袖子、胳膊一起算进去。")
    params = [
        Param("source", "涂抹器来源", "choice", "auto", 0, 0, 0,
              choices=["auto", "rod_tool", "applicator", "hand"],
              help="auto=优先杆端(rod_tool)；认不到默认不刷（避免刷到手中心）"),
        Param("fallback_hand", "认不到杆端时退回手(1=是)", "int", 0, 0, 1, 1,
              help="0=宁可不刷也不刷错位置；1=退回手中心（会偏 100~200px）"),
        Param("radius_px", "涂抹半径(像素)", "int", 70, 10, 400, 5,
              help="吸头/棉头的有效作用半径（参考视图像素）"),
        Param("down_scale", "热力图降采样倍数", "int", 4, 1, 8, 1),
        Param("heat_min", "计入覆盖的最低热度", "int", 1, 1, 255, 1,
              help="1=经过一次即算；调大可要求在该处停留更久"),
        Param("decay", "热量衰减(0=不衰减)", "int", 0, 0, 20, 1),
        Param("on", "判定达标的覆盖率", "float", 0.85, 0.05, 1.0, 0.01),
        Param("only_when_target", "无目标时不刷(1=是)", "int", 1, 0, 1, 1),
    ]

    def __init__(self, regions, params=None) -> None:
        super().__init__(regions, params)
        self.reset()

    def reset(self) -> None:
        self._heat = None                # uint8 热度图（参考视图坐标，降采样）
        self._masks: dict = {}           # region_id -> 该区域在热度图上的布尔掩膜
        self._val = [0.0] * len(self.regions)
        self._done = [False] * len(self.regions)
        self._painted = 0
        self.fell_back = False       # 本次是否退化到手位置

    # -------------------------------------------------- 热度图与区域掩膜
    def _ensure_canvas(self, ctx: DetectContext):
        ds = max(1, int(self.p["down_scale"]))
        h, w = (ctx.ref_gray.shape[0] // ds, ctx.ref_gray.shape[1] // ds)
        if self._heat is None or self._heat.shape != (h, w):
            self._heat = np.zeros((h, w), np.uint8)
            self._masks = {}
        return ds

    def _region_mask(self, ctx: DetectContext, region, ds: int) -> np.ndarray | None:
        key = (region.id, self._heat.shape)
        if key in self._masks:
            return self._masks[key]
        h, w = self._heat.shape
        m = np.zeros((h, w), np.uint8)
        pts = np.array(region.points, dtype=np.float32) * ctx.ref_scale / ds
        cv2.fillPoly(m, [np.int32(np.round(pts))], 255)
        self._masks[key] = m
        return m

    # ------------------------------------------------------------- 更新
    def targets_needed(self) -> list:
        src = str(self.p["source"])
        if src == "auto":
            return ["rod_tool", "hand"]      # 优先 rod_tool，退回 hand
        return [src]

    def update(self, ctx: DetectContext) -> None:
        ds = self._ensure_canvas(ctx)
        src = str(self.p["source"])
        if src == "auto":
            rod = list(ctx.targets_ref.get("rod_tool") or [])
            if rod:
                pts = rod
                self.fell_back = False
            elif int(self.p["fallback_hand"]):
                pts = list(ctx.targets_ref.get("hand") or [])
                self.fell_back = bool(pts)
            else:
                pts = []
                self.fell_back = False
        else:
            pts = list(ctx.targets_ref.get(src, []))
            self.fell_back = False
        if pts:
            r = max(1, int(round(float(self.p["radius_px"]) / ds)))
            for (x, y) in pts:
                cx, cy = int(round(x / ds)), int(round(y / ds))
                if 0 <= cx < self._heat.shape[1] and 0 <= cy < self._heat.shape[0]:
                    cv2.circle(self._heat, (cx, cy), r, 255, -1)
                    self._painted += 1
        elif not int(self.p["only_when_target"]) and ctx.ref_gray is not None:
            pass      # 预留：无目标时也可用运动前景刷（当前不做，避免污染）
        dec = int(self.p["decay"])
        if dec > 0:
            self._heat = np.clip(self._heat.astype(np.int16) - dec, 0, 255).astype(np.uint8)
            self._masks = {}

        thr = int(self.p["heat_min"])
        for i, region in enumerate(self.regions):
            m = self._region_mask(ctx, region, ds)
            if m is None or not m.any():
                continue
            inside = self._heat[m > 0]
            cov = float((inside >= thr).mean()) if inside.size else 0.0
            self._val[i] = cov
            self._done[i] = cov >= float(self.p["on"])

    # ------------------------------------------------------------- 输出
    def value(self, region_id: str) -> float:
        i = self._idx(region_id)
        return self._val[i] if i is not None else 0.0

    def reached(self, region_id: str) -> bool:
        i = self._idx(region_id)
        return bool(self._done[i]) if i is not None else False

    def describe(self, region_id: str) -> str:
        i = self._idx(region_id)
        return f"涂抹覆盖 {self._val[i] * 100:.0f}%" if i is not None else ""

    def heat_rgba(self, size: tuple[int, int], ds: int | None = None) -> np.ndarray | None:
        """把热度图放大成与画面同尺寸的伪彩色叠加层（参考视图坐标）。"""
        if self._heat is None:
            return None
        color = cv2.applyColorMap(self._heat, cv2.COLORMAP_JET)
        big = cv2.resize(color, size, interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(self._heat, size, interpolation=cv2.INTER_LINEAR)
        return np.dstack([big, alpha])


# --------------------------------------------------- 积木9：螺丝三态（留存/已拆）
class ScrewStateBlock(Block):
    """螺丝孔位三态：有螺丝 / 已拆（露出孔） / 被遮挡。

    判别依据：
    * 有螺丝 —— 区域内"亮且低饱和"的金属像素占比高（螺丝头是亮金属）；
    * 已拆   —— 亮金属占比低，且中心区域偏暗（露出孔/螺纹阴影）；
    * 被遮挡 —— 区域整体亮度显著低于基线（手压住了）→ 不下结论。
    状态翻转需连续若干帧确认，避免手扫过时误判。
    """

    id = "screw_state"
    name = "螺丝三态（留存/已拆/被遮挡）"
    desc = ("判断螺丝孔位是「有螺丝」「已拆」还是「被遮挡」。带状态翻转确认与遮挡保护，"
            "适合『拆四角螺丝』这类需要区分「还在 / 已拆」的工步。")
    params = [
        Param("v_min", "金属亮度下限 V", "int", 150, 60, 255, 5),
        Param("s_max", "金属饱和度上限 S", "int", 80, 10, 255, 5),
        Param("mono", "黑白模式(1=是)", "int", 0, 0, 1, 1,
              help="黑白图像没有色度，亮金属只看 V 下限；彩色模式仍用 S 上限"),
        Param("have_ratio", "判定有螺丝的亮区占比", "float", 0.35, 0.05, 0.95, 0.05),
        Param("drop_need", "相对基线的亮区下降", "float", 0.12, 0.05, 0.6, 0.01,
              help="亮区占比比基线下降这么多也判为已拆（螺丝头反光被带走）"),
        Param("hole_v", "孔的暗度上限 V", "int", 120, 20, 220, 5),
        Param("hole_ratio", "判定已拆的中心暗区占比", "float", 0.18, 0.02, 0.9, 0.02),
        Param("occlusion_ratio", "遮挡保护比", "float", 0.65, 0.2, 0.95, 0.05),
        Param("base_frames", "基线采集帧数", "int", 30, 5, 200, 5),
        Param("confirm", "状态翻转确认帧数", "int", 6, 1, 60, 1),
        Param("vote_window_s", "判定窗口(秒)", "float", 1.5, 0.3, 10.0, 0.1,
              help="在这个时间窗口内累计看到期望状态的次数"),
        Param("vote_need", "窗口内达标次数(≥)", "int", 3, 1, 30, 1,
              help="窗口内看到期望状态达到该次数就锁定，直到本轮结束"),
        Param("want", "期望状态", "choice", "hole", 0, 0, 0,
              choices=["hole", "screw"],
              help="hole=期望已拆（拆螺丝工步）；screw=期望有螺丝（装配工步）"),
    ]

    STATE_SCREW = "有螺丝"
    STATE_HOLE = "已拆"
    STATE_OCC = "被遮挡"
    STATE_UNK = "未定"

    def __init__(self, regions, params=None) -> None:
        super().__init__(regions, params)
        self.reset()

    def reset(self) -> None:
        n = len(self.regions)
        self._acc: list = [[] for _ in range(n)]
        self._base: list = [None] * n
        self._bright_acc: list = [[] for _ in range(n)]
        self._bright_base: list = [None] * n
        self._state = [self.STATE_UNK] * n
        self._pending = [None] * n
        self._pend_frames = [0] * n
        self._flip_at: list = [None] * n
        self._bright = [0.0] * n
        self._dark_c = [0.0] * n
        self._val = [0.0] * n
        # 判定性锁定：窗口内累计看到目标状态 >= vote_need 次后固定，直到 reset
        self._votes: list = [deque() for _ in range(n)]
        self._latched = [False] * n
        self._vote_count = [0] * n

    def _measure(self, ctx: DetectContext, rect, use_ref: bool = False):
        hsv = ctx.ref_hsv if use_ref else ctx.hsv
        gray = ctx.ref_gray if use_ref else ctx.gray
        if hsv is None or gray is None:
            hsv, gray = ctx.hsv, ctx.gray
        x, y, w, h = rect
        if w <= 2 or h <= 2:
            return None
        ih, iw = hsv.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(iw, x + w), min(ih, y + h)
        if x1 <= x0 or y1 <= y0:
            return None
        p_hsv = hsv[y0:y1, x0:x1]
        p_gray = gray[y0:y1, x0:x1]
        if p_hsv.size == 0:
            return None
        h, w = p_gray.shape[:2]
        metal = (p_hsv[:, :, 2] > int(self.p["v_min"]))
        if not int(self.p.get("mono", 0)):
            metal &= (p_hsv[:, :, 1] < int(self.p["s_max"]))
        bright = float(metal.mean())
        # 中心区域（孔的暗影多半在中间）
        cy0, cy1 = int(h * 0.25), int(h * 0.75)
        cx0, cx1 = int(w * 0.25), int(w * 0.75)
        center = p_gray[cy0:cy1, cx0:cx1]
        dark_c = float((center < int(self.p["hole_v"])).mean()) if center.size else 0.0
        med = float(np.median(p_gray))
        return bright, dark_c, med

    def update(self, ctx: DetectContext) -> None:
        for i, r in enumerate(self.regions):
            # 螺丝孔位优先在稳像参考视图上量：角框可能有一部分落在主板四边形
            # 之外，矫正图里会被裁掉/变成负坐标。
            rect = ctx.rects_ref.get(r.id)
            use_ref = rect is not None
            if rect is None:
                rect = ctx.rects.get(r.id)
            if rect is None:
                continue
            m = self._measure(ctx, rect, use_ref)
            if m is None:
                continue
            bright, dark_c, med = m
            self._bright[i], self._dark_c[i] = bright, dark_c
            if self._base[i] is None:
                self._acc[i].append(med)
                self._bright_acc[i].append(bright)
                if len(self._acc[i]) >= int(self.p["base_frames"]):
                    self._base[i] = float(np.median(self._acc[i]))
                    self._bright_base[i] = float(np.median(self._bright_acc[i]))
                continue
            want = self.STATE_HOLE if str(self.p["want"]) == "hole" else self.STATE_SCREW
            # 相对基线的亮区下降：螺丝头/反光被带走，但剩余孔位仍可能高于绝对阈值。
            # 右下角就是这种情况：亮区 0.72→0.44，绝对阈值 0.35 判不出来。
            drop = (self._bright_base[i] is not None and
                    bright < self._bright_base[i] - float(self.p["drop_need"]))
            # 判定当前观测状态
            if med < self._base[i] * float(self.p["occlusion_ratio"]):
                obs = self.STATE_OCC
            elif drop:
                obs = self.STATE_HOLE
            elif bright >= float(self.p["have_ratio"]):
                obs = self.STATE_SCREW
            elif dark_c >= float(self.p["hole_ratio"]):
                obs = self.STATE_HOLE
            else:
                obs = self._state[i] if self._state[i] in (self.STATE_SCREW, self.STATE_HOLE) \
                    else self.STATE_UNK
            # 判定性检测：窗口内累计看到“期望状态”达到 vote_need 次就锁定。
            # 不要求连续，手/工具短暂遮挡造成的中断不会让证据作废。
            if not self._latched[i] and obs == want:
                q = self._votes[i]
                q.append(float(ctx.t))
                window = float(self.p["vote_window_s"])
                while q and float(ctx.t) - q[0] > window:
                    q.popleft()
                self._vote_count[i] = len(q)
                if len(q) >= int(self.p["vote_need"]):
                    self._latched[i] = True
                    self._flip_at[i] = ctx.t
                    self._state[i] = want
                    self._pending[i], self._pend_frames[i] = None, 0
            if self._latched[i]:
                # 锁定后不再翻转，直到 reset（整轮结束/重新试跑）
                self._state[i] = want
                self._val[i] = 1.0
                continue
            # 连续确认后再翻转
            if obs == self.STATE_OCC:
                self._pending[i], self._pend_frames[i] = None, 0
                continue
            if obs != self._state[i]:
                if self._pending[i] == obs:
                    self._pend_frames[i] += 1
                else:
                    self._pending[i], self._pend_frames[i] = obs, 1
                if self._pend_frames[i] >= int(self.p["confirm"]):
                    self._state[i] = obs
                    self._flip_at[i] = ctx.t
                    self._pending[i], self._pend_frames[i] = None, 0
            else:
                self._pending[i], self._pend_frames[i] = None, 0
            self._val[i] = 1.0 if self._state[i] == want else 0.0

    def value(self, region_id: str) -> float:
        i = self._idx(region_id)
        return self._val[i] if i is not None else 0.0

    def reached(self, region_id: str) -> bool:
        i = self._idx(region_id)
        return bool(i is not None and self._val[i] >= 1.0)

    def describe(self, region_id: str) -> str:
        i = self._idx(region_id)
        if i is None:
            return ""
        base = f"{self._state[i]}（亮区 {self._bright[i]:.2f} / 中心暗区 {self._dark_c[i]:.2f}）"
        if self._latched[i]:
            base += (f" 已锁定（窗口 {float(self.p['vote_window_s']):.1f}s 内 "
                     f"{self._vote_count[i]} 次）")
        elif self._flip_at[i]:
            base += f" @{self._flip_at[i]:.1f}s"
        if self._pending[i]:
            base += f" →{self._pending[i]}确认中"
        return base

    def state_of(self, region_id: str) -> str:
        i = self._idx(region_id)
        return self._state[i] if i is not None else self.STATE_UNK


# --------------------------------------------- 积木10：模型检测（ONNX / YOLO）
class ModelBlock(Block):
    """在区域内调用 ONNX 检测模型，用类别得分作为判据。

    适用场景：某些目标用传统 CV 难以稳定区分时（例如"是不是手"、特定零件的有无），
    可以训练 / 下载一个小模型（YOLOv5/v8 导出的 .onnx），在**区域裁剪**上推理。

    说明
    ----
    * 走 ``cv2.dnn``，**运行时不需要 onnxruntime**（OpenCV 自带 DNN）；
    * 支持 YOLOv5/v8 常见输出布局（[1,N,85] 与 [1,84,N]）；
    * 推理较贵（CPU 上 20~60 ms/次），故提供 ``interval``：每 N 帧推理一次，
      中间帧沿用上次结果。
    """

    id = "model"
    name = "模型检测（ONNX / YOLO）"
    desc = ("在区域内调用 ONNX 检测模型（YOLO 系列输出格式），以类别得分作为判据。"
            "适合传统 CV 难分的目标；CPU 上推理较贵，建议把推理间隔调大。")
    params = [
        Param("model_path", "模型文件(.onnx)", "str", "", 0, 0, 0,
              help="YOLOv5/v8 导出的 onnx 路径；同目录同名 .names 文件可提供类别名"),
        Param("input_size", "输入尺寸", "int", 416, 160, 1280, 32),
        Param("conf", "置信度阈值", "float", 0.35, 0.05, 0.95, 0.05),
        Param("iou", "NMS IoU 阈值", "float", 0.45, 0.1, 0.9, 0.05),
        Param("target_class", "目标类别(名称或编号)", "str", "",
              help="留空=任意类别；COCO 模型可填 person；自定义模型填训练时的类名"),
        Param("scope", "推理范围", "choice", "region", 0, 0, 0,
              choices=["region", "frame"],
              help="region=只推理区域裁剪（快）；frame=整帧推理（慢）"),
        Param("region_margin", "区域外扩(像素)", "int", 60, 0, 400, 10),
        Param("count", "区域内至少检出几个", "int", 1, 1, 20, 1),
        Param("interval", "推理间隔(帧)", "int", 5, 1, 60, 1,
              help="每 N 帧推理一次，中间帧沿用上次结果"),
        Param("on", "判定达标的得分", "float", 0.4, 0.05, 0.99, 0.05),
    ]

    _CACHE: dict = {}          # 模型路径 -> (net, names)，多个区域组共用

    def __init__(self, regions, params=None) -> None:
        super().__init__(regions, params)
        self.reset()

    def reset(self) -> None:
        n = len(self.regions)
        self._val = [0.0] * n
        self._done = [False] * n
        self._count = [0] * n
        self._names: list = []
        self._frame = 0
        self._load_error = ""

    # ------------------------------------------------------------- 模型加载
    def _net(self):
        path = str(self.p["model_path"]).strip()
        if not path or not os.path.exists(path):
            self._load_error = f"模型文件不存在：{path or '（未填写）'}"
            return None
        if path in ModelBlock._CACHE:
            net, names = ModelBlock._CACHE[path]
            self._names = names
            return net
        try:
            net = cv2.dnn.readNetFromONNX(path)
        except Exception as exc:                     # noqa: BLE001
            self._load_error = f"读取模型失败：{exc}"
            return None
        names = []
        try:
            cand = os.path.splitext(path)[0] + ".names"
            if os.path.exists(cand):
                names = [ln.strip() for ln in open(cand, encoding="utf-8") if ln.strip()]
        except Exception:                            # noqa: BLE001
            names = []
        ModelBlock._CACHE[path] = (net, names)
        self._names = names
        self._load_error = ""
        return net

    def _letterbox(self, img: np.ndarray, size: int):
        h, w = img.shape[:2]
        r = min(size / max(1, w), size / max(1, h))
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img, (max(1, nw), max(1, nh)), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, np.uint8)
        dx, dy = (size - nw) // 2, (size - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        return canvas, r, dx, dy

    def _target_index(self):
        t = str(self.p["target_class"]).strip()
        if not t:
            return None
        if t.isdigit():
            return int(t)
        if self._names and t in self._names:
            return self._names.index(t)
        return -1        # 名称未知：不过滤，仅记录

    # ---------------------------------------------------------------- 推理
    def _infer(self, img: np.ndarray, size: int):
        net = self._net()
        if net is None:
            return []
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (size, size), swapRB=True, crop=False)
        net.setInput(blob)
        out = np.squeeze(net.forward())
        if out.ndim != 2:
            return []
        if out.shape[0] < out.shape[1]:        # [84, N] -> [N, 84]
            out = out.T
        if out.shape[1] < 5:
            return []
        boxes, scores, classes = [], [], []
        for row in out:
            cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            if row.shape[0] <= 6:              # 单类：只有 objectness
                cls_id, cls_score = 0, float(row[4])
            else:
                cls_scores = row[4:]
                cls_id = int(np.argmax(cls_scores))
                cls_score = float(cls_scores[cls_id])
            if cls_score < float(self.p["conf"]):
                continue
            boxes.append([int(cx - w / 2), int(cy - h / 2), int(w), int(h)])
            scores.append(cls_score)
            classes.append(cls_id)
        keep = []
        if boxes:
            idx = cv2.dnn.NMSBoxes(boxes, scores, float(self.p["conf"]), float(self.p["iou"]))
            for i in np.array(idx).reshape(-1):
                keep.append((boxes[i], scores[i], classes[i]))
        return keep

    def update(self, ctx: DetectContext) -> None:
        self._frame += 1
        if (self._frame - 1) % max(1, int(self.p["interval"])) != 0:
            return
        size = int(self.p["input_size"])
        scope = str(self.p["scope"])
        want = self._target_index()
        margin = int(self.p["region_margin"])
        n_ok = 0
        for i, r in enumerate(self.regions):
            rect = ctx.rects.get(r.id)
            if rect is None:
                continue
            x, y, w, h = rect
            if scope == "frame":
                x0, y0, x1, y1 = 0, 0, ctx.bgr.shape[1], ctx.bgr.shape[0]
            else:
                x0, y0 = max(0, x - margin), max(0, y - margin)
                x1 = min(ctx.bgr.shape[1], x + w + margin)
                y1 = min(ctx.bgr.shape[0], y + h + margin)
            crop = ctx.bgr[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            canvas, ratio, dx, dy = self._letterbox(crop, size)
            best, cnt = 0.0, 0
            for (box, score, cls_id) in self._infer(canvas, size):
                if want is not None and want >= 0 and cls_id != want:
                    continue
                bx, by, bw, bh = box
                cx = (bx + bw / 2 - dx) / max(1e-6, ratio) + x0
                cy = (by + bh / 2 - dy) / max(1e-6, ratio) + y0
                if x <= cx <= x + w and y <= cy <= y + h:
                    cnt += 1
                    best = max(best, score)
            self._count[i] = cnt
            self._val[i] = best
            self._done[i] = cnt >= int(self.p["count"]) and best >= float(self.p["on"])
            n_ok += 1 if self._done[i] else 0
        self._last = (self._load_error or
                      f"达标 {n_ok}/{len(self.regions)} 个区域，输入 {size}，范围 {scope}")

    # ---------------------------------------------------------------- 输出
    def value(self, region_id: str) -> float:
        i = self._idx(region_id)
        return self._val[i] if i is not None else 0.0

    def reached(self, region_id: str) -> bool:
        i = self._idx(region_id)
        return bool(self._done[i]) if i is not None else False

    def describe(self, region_id: str) -> str:
        i = self._idx(region_id)
        if i is None:
            return ""
        if self._load_error:
            return self._load_error
        return f"检出 {self._count[i]} 个，最好得分 {self._val[i]:.2f}"


# --------------------------------------------------------------------- 注册表
BLOCKS = {
    BlackLineBlock.id: BlackLineBlock,
    BrightBlock.id: BrightBlock,
    ColorBlock.id: ColorBlock,
    ChangeBlock.id: ChangeBlock,
    MotionBlock.id: MotionBlock,
    OcclusionBlock.id: OcclusionBlock,
    CheckpointBlock.id: CheckpointBlock,
    ApplicatorHeatBlock.id: ApplicatorHeatBlock,
    ScrewStateBlock.id: ScrewStateBlock,
    ModelBlock.id: ModelBlock,
}


def block_choices() -> list:
    """返回 (id, 中文名) 列表，供配置台下拉框使用。"""
    return [(b.id, b.name) for b in BLOCKS.values()]


def make_block(block_id: str, regions: list, params: dict | None = None) -> Block:
    if block_id not in BLOCKS:
        raise KeyError(f"未注册的检测积木: {block_id}（可选：{list(BLOCKS)}）")
    return BLOCKS[block_id](regions, params)


def describe_all() -> str:
    out = []
    for b in BLOCKS.values():
        names = "，".join(f"{p.label}={p.default}" for p in b.params)
        out.append(f"[{b.id}] {b.name}\n    {b.desc}\n    参数: {names}")
    return "\n".join(out)


if __name__ == "__main__":
    print(describe_all())

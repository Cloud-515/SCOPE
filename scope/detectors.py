"""四个工序的轻量化检测器（全部在“工件平面正视图”即矫正图上工作）。

工序与判别依据
--------------
1. 四角螺丝/垫片状态：角位区域“亮金属块占比”由有到无（或反之）的稳定变化。
2. 长边清理：翠绿色塑料尺沿长边的扫过（HSV 追踪 + 覆盖比例），辅以该边带的擦拭变化量。
3. 焊环画线：**焊环区域内是否出现明显的黑色像素线**（黑帽变换提取细黑线 + 暗像素占比），
   判定为“已检验合格”，按焊环逐格统计。
4. 吸尘清灰：运动前景的热力图在工件平面内的覆盖率。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .roi import RoiConfig

_ONES5 = np.ones((5, 5), np.uint8)      # 焊盘亮区外扩核（每帧复用，别反复分配）


# --------------------------------------------------------------------- 基础工具
def _median_small(values) -> float:
    """小列表的中位数；等价 ``np.median``，但省掉 numpy 的通用开销。

    热路径（``_settle_ok`` 每环每帧 6 次）调用的是 2~5 个元素的 Python 列表，
    ``np.median`` 单次约 30~50µs，排序后取中间值只要 1~2µs。
    """
    s = sorted(values)
    n = len(s)
    if n == 0:
        return float("nan")
    if n % 2:
        return float(s[n // 2])
    return (float(s[n // 2 - 1]) + float(s[n // 2])) / 2.0


def _u8_quantiles(values: np.ndarray, qs) -> tuple:
    """uint8 数组的多个百分位，结果与 ``np.percentile(values, q)``（linear）一致。

    焊环逐环每帧要算中位数和 85 分位；``np.percentile`` 有 100µs 级开销，
    0~255 的整数用直方图求分位数只要十几µs，且对 8bit 数据是精确等价的。
    多个分位数共用一次直方图/累加。
    """
    vals = np.asarray(values)
    if vals.dtype != np.uint8:
        return tuple(float(np.percentile(vals, q)) for q in qs)
    n = int(vals.size)
    if n == 0:
        return tuple(float("nan") for _ in qs)
    hist = np.bincount(vals.reshape(-1), minlength=256)
    cum = np.cumsum(hist)
    out = []
    for q in qs:
        idx = (n - 1) * (float(q) / 100.0)
        lo = int(idx)
        hi = int(np.ceil(idx))
        v_lo = float(np.searchsorted(cum, lo, side="right"))
        if hi == lo:
            out.append(v_lo)
            continue
        v_hi = float(np.searchsorted(cum, hi, side="right"))
        out.append(v_lo + (v_hi - v_lo) * (idx - lo))
    return tuple(out)


def _mask_ratio(mask: np.ndarray, rect: tuple[int, int, int, int]) -> float:
    """矩形内的前景占比；**先裁到图像边界再取均值**。

    角位 ROI 有一部分落在工件平面四边形之外（例如左上/左下螺丝框的左边缘
    比主板左边界还靠外），透视矫正后 rect 的 x 会是负数。以前用
    ``mask[y:y+h, x:x+w]`` 会得到空切片（负索引从尾部开始，start > stop），
    占比恒为 0，导致这两个角永远判不出变化。这里按可见部分统计。
    """
    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return 0.0
    ih, iw = mask.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(iw, x + w), min(ih, y + h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    patch = mask[y0:y1, x0:x1]
    return float(patch.mean() / 255.0) if patch.size else 0.0


def _patch(img: np.ndarray, rect: tuple[int, int, int, int], shrink: int = 0) -> np.ndarray:
    x, y, w, h = rect
    x += shrink
    y += shrink
    w -= 2 * shrink
    h -= 2 * shrink
    ih, iw = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(iw, x + w), min(ih, y + h)
    return img[y0:y1, x0:x1]


# ----------------------------------------------------------------- 工序1 四角
@dataclass
class CornerState:
    name: str
    light_ratio: float = 0.0       # 金属亮核面积占比（调试/回放用）
    contrast: float = 0.0          # 亮核相对垫片灰度的对比度
    metal_area: int = 0            # 亮核面积（patch 像素）
    shadow: float = 0.0            # 亮核下方暗投影占比（螺丝头才有）
    motion: float = 0.0            # 角块局部帧差占比（运动门控）
    stable_frames: int = 0         # 当前观测的连续帧数
    state: str = "未定"            # 有螺丝 / 已拆 / 未定
    present: bool = False          # 当前观测是否“有螺丝”
    changed: bool = False          # 是否已确认过目标状态
    removed: bool = False          # 已确认“已拆”
    installed: bool = False        # 已确认“有螺丝”
    done: bool = False             # 按 want 方向判定的完成标记

    @property
    def ok(self) -> bool:
        return self.done


def _quad_rect(quad, scale: float = 1.0) -> tuple[int, int, int, int]:
    """四边形 -> 轴对齐矩形（参考视图坐标）。"""
    p = np.asarray(quad, dtype=np.float32).reshape(-1, 2) * float(scale)
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    return (int(round(x0)), int(round(y0)),
            max(1, int(round(x1 - x0))), max(1, int(round(y1 - y0))))


_ELLIPSE3 = np.ones((3, 3), np.uint8)


class CornerShimDetector:
    """四角螺丝/垫片拆装：**绝对状态**判别（不依赖“拆前→拆后”的亮度跳变）。

    参考现场截图（视频内拧螺丝参考/*.png）总结的判据
    ---------------------------------------------------
    * 有螺丝：垫片上有一块**紧凑的亮金属核**（螺丝头），且头部下方有**深色投影**；
      投影是立体件最稳定的证据——刮痕/反光没有投影。
    * 无螺丝：垫片是平坦的灰色，只剩一道**细白刮痕**（亮核很小、无投影）。
    * 手/工具遮挡：局部帧差大、或垫片灰度异常 → 本帧不判。

    旧版为什么超时
    --------------
    旧判据要求“亮区占比相对基线稳定下降”。现场有两个致命问题：
    1) 四角螺丝是**夹具/托盘上的**，托盘进场时有的角螺丝已经被拆掉；
       检测器从未见过“有螺丝”的基线，就永远等不到“下降”，只能超时；
    2) 托盘被搬运时画面剧烈变化，基线里的“螺丝”可能锁到支架/反光上，
       于是还没拆就误判（现场出现 6s 就报 2/4 的情况）。

    本版做法
    --------
    1. 每个角取一个小块（``search_expand`` 倍 ROI，缩放到 ``patch_size``），
       用**低饱和像素的 35 分位亮度**估计垫片灰度，亮核阈值 = 垫片灰度 + ``bright_delta``；
    2. 形态学腐蚀去掉 1~2px 的细线（刮痕/毛刺），只留紧凑亮核；
       取离块中心最近、且不接触边界的连通域，量面积/短边/长边/填充率/投影；
    3. 亮核大（面积、短边）或**下方有投影** → 有螺丝；亮核小而扁且无投影 → 已拆；
    4. 时序上：先见过螺丝的角，连续 ``confirm`` 帧目标状态即确认；
       没见过螺丝的角（进场即已拆），要求最近 ``settle_frames`` 帧里
       ≥80% 都是目标状态且没有相反状态，才确认——避免画面乱时早期误锁。
    5. 确认后本周期内锁定，直到 reset（整轮结束/重新试跑）。

    参数约定
    --------
    旧参数（hi/lo/change_need/use_contrast/template_* 等）保留只为兼容配方文件，
    不再参与判定；新判据可用 ``bright_delta`` / ``*_area_frac`` / ``*_side_frac`` /
    ``screw_shadow_frac`` / ``settle_frames`` / ``confirm`` 调整。
    """

    STATE_SCREW = "有螺丝"
    STATE_HOLE = "已拆"
    STATE_UNK = "未定"

    def __init__(self, roi: RoiConfig, light_v: int = 150, sat_max: int = 80,
                 hi: float = 0.45, lo: float = 0.25, stable_need: int = 6,
                 change_need: float = 0.12, std_max: float = 0.12,
                 history: int = 12, want: str = "removed",
                 use_ref_view: bool = True, ref_scale: float = 0.5,
                 patch_size: int = 80, use_contrast: int = 0,
                 contrast_drop: float = 0.45, area_drop: float = 0.45,
                 screw_gate_px: int = 0, motion_max: float = 0.18,
                 motion_thr: int = 18, template_search_px: int = 8,
                 template_min: float = 0.45, search_expand: float = 1.25,
                 bright_delta: float = 30.0, metal_s_max: int = 95,
                 blob_fill_min: float = 0.40, blob_contrast_min: float = 18.0,
                 screw_area_frac: float = 0.020, screw_side_frac: float = 0.20,
                 screw_max_side_frac: float = 0.60,
                 screw_shadow_frac: float = 0.22,
                 screw_shadow_area_frac: float = 0.008,
                 screw_shadow_side_frac: float = 0.07,
                 hole_area_frac: float = 0.0010, hole_side_frac: float = 0.18,
                 hole_max_side_frac: float = 0.34, hole_shadow_max: float = 0.12,
                 pad_v_lo: int = 55, pad_v_hi: int = 215,
                 settle_frames: int = 36, confirm: int = 12,
                 mono: bool = False) -> None:
        self.roi = roi
        self.mono = bool(mono)
        # ---- 兼容旧配方的字段（不再参与判定）
        self.light_v = int(light_v)
        self.sat_max = int(sat_max)
        self.hi = float(hi)
        self.lo = float(lo)
        self.stable_need = max(1, int(stable_need))
        self.change_need = float(change_need)
        self.std_max = float(std_max)
        self.use_contrast = int(use_contrast)
        self.contrast_drop = float(contrast_drop)
        self.area_drop = float(area_drop)
        self.screw_gate_px = int(screw_gate_px)
        self.template_search_px = int(template_search_px)
        self.template_min = float(template_min)
        self.history = int(history)
        # ---- 新判据
        self.want = str(want or "removed")
        self.use_ref_view = bool(use_ref_view)
        self.ref_scale = float(ref_scale)
        self.patch_size = max(32, int(patch_size))
        self.search_expand = float(np.clip(search_expand, 1.0, 4.0))
        self.motion_max = float(np.clip(motion_max, 0.0, 1.0))
        self.motion_thr = int(motion_thr)
        self.bright_delta = float(bright_delta)
        self.metal_s_max = int(metal_s_max)
        self.blob_fill_min = float(blob_fill_min)
        self.blob_contrast_min = float(blob_contrast_min)
        self.screw_area_frac = float(screw_area_frac)
        self.screw_side_frac = float(screw_side_frac)
        self.screw_max_side_frac = float(screw_max_side_frac)
        self.screw_shadow_frac = float(screw_shadow_frac)
        self.screw_shadow_area_frac = float(screw_shadow_area_frac)
        self.screw_shadow_side_frac = float(screw_shadow_side_frac)
        self.hole_area_frac = float(hole_area_frac)
        self.hole_side_frac = float(hole_side_frac)
        self.hole_max_side_frac = float(hole_max_side_frac)
        self.hole_shadow_max = float(hole_shadow_max)
        self.pad_v_lo = int(pad_v_lo)
        self.pad_v_hi = int(pad_v_hi)
        self.settle_frames = max(8, int(settle_frames))
        self.confirm = max(2, int(confirm))

        if self.use_ref_view:
            self.rects = [_quad_rect(c.quad, self.ref_scale) for c in roi.corners]
        else:
            self.rects = [c.rect_in(roi.H_board) for c in roi.corners]
        self.states = [CornerState(c.name) for c in roi.corners]
        n = len(roi.corners)
        self._prev_patch: list[np.ndarray | None] = [None] * n
        self.reset()

    # ------------------------------------------------------------ 状态清理
    def reset(self) -> None:
        """清空整轮观测/判定（换轮次/重新试跑）。"""
        n = len(self.rects)
        self._window: list[deque] = [deque(maxlen=self.settle_frames) for _ in range(n)]
        self._seen: list[set] = [set() for _ in range(n)]
        self._run_h: list[int] = [0] * n
        self._run_s: list[int] = [0] * n
        self._latched: list[bool] = [False] * n
        self._flip_at: list[float | None] = [None] * n
        self._prev_gray: list[np.ndarray | None] = [None] * n
        for st in self.states:
            st.light_ratio = 0.0
            st.contrast = 0.0
            st.metal_area = 0
            st.shadow = 0.0
            st.motion = 0.0
            st.stable_frames = 0
            st.state = self.STATE_UNK
            st.present = False
            st.changed = False
            st.removed = False
            st.installed = False
            st.done = False

    def reset_evidence(self) -> None:
        """只清完成证据，保留“见过螺丝/刮痕”的观测历史（工步解锁瞬间用）。"""
        for i in range(len(self.rects)):
            self._latched[i] = False
            self._run_h[i] = self._run_s[i] = 0
            self._window[i].clear()
            st = self.states[i]
            st.changed = False
            st.removed = False
            st.installed = False
            st.done = False

    # ------------------------------------------------------------ 单块判别
    def _classify(self, patch: np.ndarray) -> tuple[str, dict]:
        """单块三态判别：screw / hole / unknown。

        在 patch 内找“紧凑亮金属核”：阈值取垫片灰度（低饱和像素 35 分位）+ delta，
        3x3 腐蚀去掉细线；取离中心最近且不贴边的连通域，再量投影。
        """
        S = patch.shape[0]
        if S < 16 or patch.size == 0:
            return "unknown", {}
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        v, s = hsv[:, :, 2], hsv[:, :, 1]
        neutral = (np.ones_like(s, dtype=bool) if self.mono
                   else s < self.metal_s_max)
        if not neutral.any():
            return "unknown", {}
        pad = float(np.percentile(v[neutral], 35))
        thr = max(float(self.light_v), pad + self.bright_delta)
        metal = ((v > thr) & neutral).astype(np.uint8)
        core = cv2.erode(metal, _ELLIPSE3, iterations=1)
        cnt, lab, stats, cent = cv2.connectedComponentsWithStats(core, 8)
        s2 = float(S * S)
        c0 = (S - 1) / 2.0
        cands = []
        for k in range(1, cnt):
            x, y = int(stats[k, 0]), int(stats[k, 1])
            w, h = int(stats[k, 2]), int(stats[k, 3])
            a = int(stats[k, 4])
            if a < max(6, int(self.hole_area_frac * s2 * 0.7)):
                continue
            if x <= 1 or y <= 1 or x + w >= S - 1 or y + h >= S - 1:
                continue
            if a > 0.30 * s2 or max(w, h) > 0.75 * S:
                continue
            d = float(np.hypot(cent[k][0] - c0, cent[k][1] - c0))
            cands.append((d, k, x, y, w, h, a))
        if not cands:
            return "unknown", {"pad": pad, "thr": thr}
        _, k, x, y, w, h, a = min(cands, key=lambda z: z[0])
        fill = a / max(1, w * h)
        mn, mx = min(w, h), max(w, h)
        contrast = float(v[lab == k].mean()) - pad
        # 投影带：亮核正下方（高度 0.8*h，宽度同亮核）里“明显比垫片暗”的占比
        y0 = min(S - 1, y + h)
        y1 = min(S, y0 + max(3, int(h * 0.8)))
        band = v[y0:y1, x:x + w]
        shadow = float((band < pad - 45).mean()) if band.size else 0.0
        info = {"pad": pad, "thr": thr, "area": a, "mn": mn, "mx": mx,
                "fill": fill, "contrast": contrast, "shadow": shadow,
                "light_ratio": a / s2}
        if not (self.pad_v_lo <= pad <= self.pad_v_hi):
            return "unknown", info
        if contrast < self.blob_contrast_min or fill < self.blob_fill_min:
            return "unknown", info
        # 有螺丝：要么亮核够大够紧凑（螺丝头），要么亮核下方有明确投影
        if ((self.screw_shadow_frac > 0 and shadow >= self.screw_shadow_frac
             and a >= self.screw_shadow_area_frac * s2
             and mn >= self.screw_shadow_side_frac * S)
                or (a >= self.screw_area_frac * s2
                    and mn >= self.screw_side_frac * S
                    and mx <= self.screw_max_side_frac * S)):
            return "screw", info
        # 已拆：只剩细小刮痕，且没有投影
        if (a >= self.hole_area_frac * s2
                and mn <= self.hole_side_frac * S
                and mx <= self.hole_max_side_frac * S
                and shadow <= self.hole_shadow_max):
            return "hole", info
        return "unknown", info

    # ------------------------------------------------------------ 时序判定
    def _feed(self, i: int, patch: np.ndarray | None, warmup: bool,
              active: bool, t: float = 0.0) -> None:
        st = self.states[i]
        if self._latched[i]:
            # 已确认完成：结果不会再变，不必每帧重新分类（省 4 角 × ~0.7ms）
            st.done = True
            return
        if patch is None:
            st.state = self.STATE_UNK
            self._run_h[i] = self._run_s[i] = 0
            return
        label, info = self._classify(patch)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        prev = self._prev_gray[i]
        motion = 0.0
        if prev is not None and prev.shape == gray.shape:
            motion = float((cv2.absdiff(gray, prev) > self.motion_thr).mean())
        self._prev_gray[i] = gray
        st.motion = motion
        if info:
            st.light_ratio = float(info.get("light_ratio", 0.0))
            st.contrast = float(info.get("contrast", 0.0))
            st.metal_area = int(info.get("area", 0))
            st.shadow = float(info.get("shadow", 0.0))
        # 手/工具经过：局部帧差大，本帧不判
        if motion > self.motion_max:
            label = "unknown"
            st.state = self.STATE_UNK
            self._run_h[i] = self._run_s[i] = 0

        win = self._window[i]
        win.append(label)
        if label == "hole":
            self._run_h[i] += 1
            self._run_s[i] = 0
        elif label == "screw":
            self._run_s[i] += 1
            self._run_h[i] = 0
        else:
            self._run_h[i] = self._run_s[i] = 0
        # 某状态在最近窗口里出现过 >=3 帧，就认为“见过”它
        for lab in ("hole", "screw"):
            if sum(1 for x in win if x == lab) >= 3:
                self._seen[i].add(lab)

        run = self._run_h[i] if label == "hole" else self._run_s[i]
        st.stable_frames = run
        st.state = {"screw": self.STATE_SCREW, "hole": self.STATE_HOLE}.get(
            label, self.STATE_UNK)
        st.present = label == "screw"

        if warmup or not active:
            return

        if self.want in ("removed", "hole"):
            targets = ("hole",)
        elif self.want in ("installed", "screw"):
            targets = ("screw",)
        else:                                    # any：任一状态确认即完成
            targets = ("hole", "screw")

        ok_label = None
        if label in targets:
            other = "screw" if label == "hole" else "hole"
            if other in self._seen[i] and run >= self.confirm:
                # 快速路径：见过相反状态（螺丝→已拆）后连续 confirm 帧即确认
                ok_label = label
            elif other not in self._seen[i]:
                # 慢速路径：进场即已是该状态（螺丝早已拆好），要求窗口基本占满
                need = int(self.settle_frames * 0.8)
                filled = len(win) >= need
                n_t = sum(1 for x in win if x == label)
                n_o = sum(1 for x in win if x == other)
                if filled and n_t >= need and n_o == 0:
                    ok_label = label
        if ok_label is not None:
            self._latched[i] = True
            st.changed = True
            st.removed = ok_label == "hole"
            st.installed = ok_label == "screw"
            st.done = True
            st.stable_frames = run
            self._flip_at[i] = t

    # ------------------------------------------------------------ 对外接口
    def update(self, image: np.ndarray, warmup: bool = False,
               hsv: np.ndarray | None = None, active: bool = True,
               t: float = 0.0) -> list[CornerState]:
        """整幅（参考视图）模式：从矩形区域裁块后走同一套判据。"""
        for i, rect in enumerate(self.rects):
            patch = self._patch_from_rect(image, rect)
            self._feed(i, patch, warmup, active, t)
        return self.states

    def update_frame(self, frame: np.ndarray, ref_to_frame: np.ndarray,
                     warmup: bool = False, active: bool = True,
                     t: float = 0.0) -> list[CornerState]:
        """逐角局部采样（主程序路径，省整幅稳像）。"""
        S = self.patch_size
        dst = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
        for i, c in enumerate(self.roi.corners):
            patch = None
            try:
                q = np.asarray(c.quad, dtype=np.float32).reshape(-1, 2)
                center = q.mean(axis=0)
                q = center + (q - center) * self.search_expand
                src = cv2.perspectiveTransform(
                    q.reshape(-1, 1, 2),
                    np.asarray(ref_to_frame, dtype=np.float64)).reshape(-1, 2)
                M = cv2.getPerspectiveTransform(src.astype(np.float32), dst)
                patch = cv2.warpPerspective(frame, M, (S, S), flags=cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_REPLICATE)
            except (cv2.error, ValueError):
                patch = None
            self._feed(i, patch, warmup, active, t)
        return self.states

    def _patch_from_rect(self, image: np.ndarray, rect: tuple[int, int, int, int]):
        """参考视图矩形 → patch（向外扩 20% 再缩放到 patch_size）。"""
        x, y, w, h = rect
        ih, iw = image.shape[:2]
        cx, cy = x + w / 2.0, y + h / 2.0
        half = max(w, h) * 0.6
        x0, y0 = int(round(cx - half)), int(round(cy - half))
        x1, y1 = int(round(cx + half)), int(round(cy + half))
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(iw, x1), min(ih, y1)
        if x1 <= x0 or y1 <= y0:
            return None
        patch = image[y0:y1, x0:x1]
        if patch.size == 0:
            return None
        return cv2.resize(patch, (self.patch_size, self.patch_size),
                          interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------- 工序2 长边
@dataclass
class EdgeState:
    name: str
    green_ratio: float = 0.0
    coverage: float = 0.0          # 该长边被“扫过”的横向覆盖比例
    change_ratio: float = 0.0
    done: bool = False


class EdgeSweepDetector:
    """长边清理（撕贴纸/擦拭/刮拉）检测。

    判据：把长边分成若干横格，逐格比较“当前外观 vs 起始基线”的变化；
    只有**连续多帧**都明显变化的格子才计为“已处理”，从而抑制光照漂移与瞬时遮挡。
    同时统计翠绿色物体占比（若现场使用绿色塑料尺可直接体现）。
    """

    def __init__(self, roi: RoiConfig, bins: int = 40,
                 green_h=(35, 95), green_s: int = 80, green_v: int = 70,
                 diff_need: float = 45.0, confirm: int = 15,
                 cover_need: float = 0.5, base_frames: int = 30,
                 hot_frac: float = 0.12, green_hit: float = 0.05) -> None:
        self.roi = roi
        self.bins = bins
        self.green_lo = np.array([green_h[0], green_s, green_v])
        self.green_hi = np.array([green_h[1], 255, 255])
        self.diff_need = diff_need
        self.confirm = confirm
        self.cover_need = cover_need
        self.base_frames = base_frames
        self.hot_frac = hot_frac            # 格内判定“有变化”的像素占比
        self.green_hit = green_hit          # 绿色物体扫过该格的列占比阈值
        self.rects = [e.rect_in(roi.H_board) for e in roi.long_edges]
        self.states = [EdgeState(e.name) for e in roi.long_edges]
        self._base: list[np.ndarray | None] = [None] * len(roi.long_edges)
        self._base_acc: list[list] = [[] for _ in roi.long_edges]
        self._count = [np.zeros(bins, np.int32) for _ in roi.long_edges]
        self._green_hit = [np.zeros(bins, bool) for _ in roi.long_edges]

    def reset(self) -> None:
        for i in range(len(self.rects)):
            self._base[i] = None
            self._base_acc[i].clear()
            self._count[i][:] = 0
            self._green_hit[i][:] = False
            self.states[i].done = False
            self.states[i].coverage = 0.0

    def reset_counts(self) -> None:
        """只清覆盖率计数，保留已建立的基线（工步解锁瞬间用）。"""
        for i in range(len(self.rects)):
            self._count[i][:] = 0
            self._green_hit[i][:] = False
            self.states[i].done = False
            self.states[i].coverage = 0.0

    def update(self, rect_bgr: np.ndarray, hsv: np.ndarray | None = None,
               gray: np.ndarray | None = None, active: bool = True) -> list[EdgeState]:
        if hsv is None:
            hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
        if gray is None:
            gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
        green = cv2.inRange(hsv, self.green_lo, self.green_hi)
        green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        for i, (rect, st) in enumerate(zip(self.rects, self.states)):
            x, y, w, h = rect
            if w <= 0 or h <= 0:
                continue
            patch = gray[y:y + h, x:x + w]
            gmask = green[y:y + h, x:x + w]
            if patch.size == 0 or gmask.size == 0:
                continue
            st.green_ratio = float((gmask > 0).mean())

            # 采集基线
            if self._base[i] is None:
                self._base_acc[i].append(patch.astype(np.float32))
                if len(self._base_acc[i]) >= self.base_frames:
                    self._base[i] = np.median(np.stack(self._base_acc[i]), axis=0)
                    self._base_acc[i].clear()
                continue

            if not active:
                # 影子评估：基线已建立，但不累计覆盖率/完成证据
                st.coverage = 0.0
                st.done = False
                continue

            diff = np.abs(patch.astype(np.float32) - self._base[i])
            drift = float(np.median(diff))          # 全带中位差：代表曝光/整体漂移
            changed = (diff - drift) > self.diff_need
            # 分箱统计：每格取该格内“变化像素占比”
            edges = np.linspace(0, w, self.bins + 1).astype(int)
            frac = np.array([
                float(changed[:, edges[k]:edges[k + 1]].mean())
                if changed[:, edges[k]:edges[k + 1]].size else 0.0
                for k in range(self.bins)
            ])
            hot = frac > self.hot_frac
            self._count[i] = np.where(hot, self._count[i] + 1, self._count[i] - 1).clip(0)
            # 绿色物体扫过的格子
            if st.green_ratio > 0.01:
                cols = (gmask > 0).mean(axis=0)
                idx = np.linspace(0, w - 1, self.bins).astype(int)
                self._green_hit[i] |= cols[idx] > self.green_hit
            done_bins = (self._count[i] >= self.confirm) | self._green_hit[i]
            st.coverage = float(done_bins.mean())
            st.change_ratio = float(changed.mean())
            st.done = st.coverage >= self.cover_need
        return self.states


# ------------------------------------------------- 工序2 长边贴纸残留（绝对判据）
@dataclass
class StickerState:
    """一条长边的贴纸观测结果。"""
    name: str
    count: int = 0                 # 当前帧有效贴纸条数
    area: int = 0                  # 最大一块的面积
    present: bool = False          # 连续确认过“有贴纸”
    done: bool = False             # 连续确认过“没有贴纸”= 该边已撕好
    occluded: bool = False         # 手/手套/眩光挡住，本帧不作证据
    clear_run: int = 0
    present_run: int = 0
    seen: bool = False             # 本轮是否见过贴纸
    boxes: list = field(default_factory=list)   # 矫正图坐标 (x, y, w, h, area)


class EdgeStickerDetector:
    """两长边黄色贴纸残留：**存在性**判绝对状态，0 张 = 已撕好。

    与 ``EdgeSweepDetector`` 的区别：那个要求“看到长边外观被改过”（覆盖率），
    进场时贴纸就已经撕掉的板子永远过不了；这里只问“现在还数不数得到贴纸”。

    可分性（实测，矫正图 1300x430）：
    * 贴纸 H 26–32、S 86–100、min(R,G)-B 53–100，面积 635–1053px²；
    * FPC 金带 H 18–24、S≈200、色差 104–146（高光也 ≥165），整条 1300px 长；
    * 银白件色差 ≤30。因此靠 H 下限 + S 上限 + 色差上下限就能把金带切干净。
    """

    def __init__(self, roi: RoiConfig, hue=(25, 36), s_min: int = 55, s_max: int = 175,
                 v_min: int = 140, chroma_min: int = 40, chroma_max: int = 110,
                 area_min: int = 400, area_max: int = 20000,
                 side_min: int = 12, side_max: int = 150, ar_max: float = 6.0,
                 fill_min: float = 0.35, trim_end: float = 0.03,
                 present_need: int = 3, clear_need: int = 15, static_px: int = 10,
                 occl_col: float = 0.4, occl_frac: float = 0.04,
                 glare_v: int = 250, glare_s: int = 25, glare_frac: float = 0.5,
                 close_px: int = 5, open_px: int = 3,
                 mono: bool = False, mono_contrast: int = 30,
                 mono_v_min: int = 90, mono_edge_max: float = 0.16,
                 mono_bg_scale: int = 2, mono_bg_kernel: int = 15) -> None:
        self.roi = roi
        self.mono = bool(mono)
        self.mono_contrast = int(mono_contrast)
        self.mono_v_min = int(mono_v_min)
        self.mono_edge_max = float(mono_edge_max)
        self.mono_bg_scale = max(1, int(mono_bg_scale))
        self.mono_bg_kernel = max(3, int(mono_bg_kernel) | 1)
        self.lo = np.array([int(hue[0]), int(s_min), int(v_min)])
        self.hi = np.array([int(hue[1]), int(s_max), 255])
        self.chroma_min = int(chroma_min)
        self.chroma_max = int(chroma_max)
        self.area_min = int(area_min)
        self.area_max = int(area_max)
        self.side_min = int(side_min)
        self.side_max = int(side_max)
        self.ar_max = float(ar_max)
        self.fill_min = float(fill_min)
        self.trim_end = float(trim_end)
        self.present_need = max(1, int(present_need))
        self.clear_need = max(1, int(clear_need))
        self.static_px = max(0, int(static_px))
        self.occl_col = float(occl_col)
        self.occl_frac = float(occl_frac)
        self.glare_v = int(glare_v)
        self.glare_s = int(glare_s)
        self.glare_frac = float(glare_frac)
        self._close = np.ones((max(1, int(close_px)),) * 2, np.uint8)
        self._open = np.ones((max(1, int(open_px)),) * 2, np.uint8)

        # 贴纸带：优先用专用 ROI 组，缺失时退回 long_edges（旧标定文件不改也能跑）
        quads = list(getattr(roi, "long_sticker", None) or roi.long_edges)
        rw, rh = roi.rect_size
        self.bands = []            # [(box, poly_mask, col_height, poly_rect)]
        for q in quads:
            poly = cv2.perspectiveTransform(
                np.asarray(q.quad, np.float32).reshape(-1, 1, 2), roi.H_board).reshape(-1, 2)
            x0f, y0f = poly.min(axis=0)
            x1f, y1f = poly.max(axis=0)
            span = max(1.0, x1f - x0f)
            x0 = int(np.floor(x0f + span * self.trim_end))
            x1 = int(np.ceil(x1f - span * self.trim_end))
            y0 = int(np.floor(y0f))
            y1 = int(np.ceil(y1f))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(int(rw), x1), min(int(rh), y1)
            w, h = max(1, x1 - x0), max(1, y1 - y0)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [np.int32(np.round(poly - [x0, y0]))], 255)
            col_h = np.maximum(1.0, mask.sum(axis=0) / 255.0)
            self.bands.append(((x0, y0, w, h), mask, col_h, poly))
        self.states = [StickerState(getattr(q, "name", f"长边{i}"))
                       for i, q in enumerate(quads)]
        self._prev: list[list[tuple[float, float]]] = [[] for _ in self.states]

    # ------------------------------------------------------------ 外部操作
    def reset(self) -> None:
        for st in self.states:
            st.count = 0
            st.area = 0
            st.present = False
            st.done = False
            st.occluded = False
            st.clear_run = 0
            st.present_run = 0
            st.seen = False
            st.boxes = []
        for prev in self._prev:
            prev.clear()

    def reset_evidence(self) -> None:
        """工步解锁瞬间清证据：保留当前观测，只清“已撕”的累计。"""
        for st in self.states:
            st.done = False
            st.seen = False
            st.clear_run = 0
            st.present_run = 0

    # ------------------------------------------------------------ 主更新
    def update(self, rect_bgr: np.ndarray, hsv: np.ndarray | None = None,
               gray: np.ndarray | None = None, active: bool = True) -> list[StickerState]:
        if rect_bgr is None or not self.bands:
            return self.states
        if hsv is None or hsv.shape[:2] != rect_bgr.shape[:2]:
            hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
        if gray is None or gray.shape[:2] != rect_bgr.shape[:2]:
            gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
        for i, (st, (box, pmask, col_h, _poly)) in enumerate(zip(self.states, self.bands)):
            x, y, w, h = box
            crop = rect_bgr[y:y + h, x:x + w]
            hc = hsv[y:y + h, x:x + w]
            gc = gray[y:y + h, x:x + w]
            if crop.size == 0:
                continue
            is_band = pmask > 0

            # 遮挡/眩光：彩色用肤色/蓝手套；黑白没有色相，只保留眩光判据。
            glare = ((hc[:, :, 2] > self.glare_v) & (hc[:, :, 1] < self.glare_s)) & is_band
            if self.mono:
                occ_cols = np.zeros(crop.shape[1], np.float32)
            else:
                skin = cv2.inRange(hc, (0, 40, 80), (22, 190, 255))
                glove = cv2.inRange(hc, (95, 60, 60), (135, 255, 255))
                occ = ((skin | glove) > 0) & is_band
                occ_cols = occ.sum(axis=0) / col_h
            st.occluded = bool((occ_cols > self.occl_col).mean() > self.occl_frac
                               or glare.sum() / max(1, int(is_band.sum())) > self.glare_frac)

            if self.mono:
                # 灰度替代：局部中值背景上的“亮块” + 形状/纹理过滤。
                # 优化：背景在 1/N 分辨率上算，再上采样；避免每条边带每帧
                # 做全分辨率 31x31 中值。
                ds = self.mono_bg_scale
                sw = max(8, gc.shape[1] // ds)
                sh = max(8, gc.shape[0] // ds)
                small = cv2.resize(gc, (sw, sh), interpolation=cv2.INTER_AREA)
                kk = min(self.mono_bg_kernel, (min(small.shape[:2]) | 1))
                bg_small = cv2.medianBlur(small, kk)
                bg = cv2.resize(bg_small, (gc.shape[1], gc.shape[0]),
                                interpolation=cv2.INTER_LINEAR)
                diff = gc.astype(np.int16) - bg.astype(np.int16)
                mask = ((diff > self.mono_contrast) &
                        (gc >= self.mono_v_min) & is_band).astype(np.uint8) * 255
            else:
                # 淡黄掩膜：H/S/V + 色差上下限（上限切 FPC 金带高光）
                mask = cv2.inRange(hc, self.lo, self.hi)
                b_, g_, r_ = [crop[:, :, i].astype(np.int16) for i in range(3)]
                chroma = np.minimum(g_, r_) - b_
                bad = (chroma < self.chroma_min) | (chroma > self.chroma_max)
                mask[bad | ~is_band] = 0
            if self._close.size > 1:
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._close)
            if self._open.size > 1:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open)
            mask[~is_band] = 0

            blobs = []
            n, _lab, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
            for j in range(1, n):
                bx, by, bw, bh, a = [int(v) for v in stats[j]]
                if not (self.area_min <= a <= self.area_max):
                    continue
                if min(bw, bh) < self.side_min or max(bw, bh) > self.side_max:
                    continue
                if max(bw, bh) / max(1, min(bw, bh)) > self.ar_max:
                    continue
                if a / max(1, bw * bh) < self.fill_min:
                    continue
                # 左右两端贴边 = 面板外的黄抹布/黄设备碎片，剔除（上下允许截断）
                if bx <= 0 or bx + bw >= crop.shape[1] - 1:
                    continue
                if self.mono:
                    # FPC 金带在灰度里也亮，但电路纹理的 Canny 密度明显更高
                    sub = gc[by:by + bh, bx:bx + bw]
                    edge = cv2.Canny(sub, 40, 120)
                    if float(edge.mean()) / 255.0 > self.mono_edge_max:
                        continue
                blobs.append((a, bx + x, by + y, bw, bh))
            blobs.sort(reverse=True)
            # 贴纸静止、吸尘杆在动：只保留与上一帧位置一致（≤static_px）的块，
            # 黄色工具扫过时不会变成“有贴纸”。首帧无参照时先按原样显示。
            centers = [(bx + bw / 2.0, by + bh / 2.0)
                       for _a, bx, by, bw, bh in blobs]
            if self.static_px > 0 and self._prev[i]:
                blobs = [b for b, (cx, cy) in zip(blobs, centers)
                         if any(abs(cx - px) <= self.static_px
                                and abs(cy - py) <= self.static_px
                                for px, py in self._prev[i])]
            self._prev[i] = centers
            st.count = len(blobs)
            st.area = blobs[0][0] if blobs else 0
            st.boxes = [(bx, by, bw, bh, a) for a, bx, by, bw, bh in blobs]

            if not active:
                # 未解锁/工步已结束：只做观测展示，不累计证据；
                # done 是已确认的结论，不能因为工步结束就抹掉（HUD 要一直显示）
                st.clear_run = 0
                st.present_run = 0
                st.present = st.count > 0
                continue
            if st.done:                 # 已确认撕好：本轮不再改判
                st.present = False
                continue
            if st.occluded:
                # 遮挡帧不给任何一方证据：手挡着时不能把贴纸算成“已撕”
                st.clear_run = 0
                st.present_run = 0
                st.present = st.present and st.count > 0
                continue
            if st.count > 0:
                st.present_run += 1
                st.clear_run = 0
                st.seen = True
            else:
                st.present_run = 0
                st.clear_run += 1
            st.present = st.present_run >= self.present_need
            if st.clear_run >= self.clear_need:
                st.done = True
                st.present = False
        return self.states

    # ------------------------------------------------------------ 展示
    @property
    def cleared(self) -> int:
        return sum(1 for s in self.states if s.done)

    def progress(self) -> float:
        return self.cleared / max(1, len(self.states))


# ----------------------------------------------------------------- 工序3 焊环
@dataclass
class RingState:
    name: str
    row: int
    col: int
    line_ratio: float = 0.0        # 当前帧的线证据占比（v2：过滤后的暗线像素/焊盘面积）
    dark_ratio: float = 0.0        # 暗像素占比（用于接触/遮挡判定）
    marked: bool = False
    backfill: bool = False        # 顺序门控跳过后，等待工人回头补做
    marked_at: float = 0.0
    state: str = "idle"            # idle | contact | verify | marked | preink
    contact: bool = False
    glare: float = 0.0
    preink: bool = False           # 解锁前已有线（工艺允许时按 preink_mode 处理）


class WeldMarkDetector:
    """焊环画线 v2：**先接触、后出线、再复查**，抗笔经过与反光。

    与旧版的区别
    ------------
    1. 不再用单帧黑帽占比做完成判据。每个环在解锁前采一张**基线图**，
       之后用 ``基线 - 当前`` 的局部变暗找“新出现的线”；焊盘孔、螺钉、
       黑色塑料这些静态暗结构会被基线消掉。
    2. 线必须同时满足：在焊盘亮区内、长度/宽度/长宽比在笔画范围、
       质心在焊盘内部——手/笔杆（太粗）、跟踪残差（1px 边）、焊盘边缘都会被剔除。
    3. 每环状态机 ``idle -> contact -> verify -> marked``：
       只有“明显遮挡结束之后仍然持续存在的线”才算画线；笔经过只产生接触，
       接触结束后线消失，不会标记。
    4. 眩光帧（``V>glare_v & S<glare_s`` 占比过高）跳过，不扣证据；
       证据图逐像素取 max，画线过程中只要有一小段不反光就能检出。
    5. 标记后 ``recheck_s`` 复查；线消失且没有新的接触则撤销，避免一次性误锁。
    """

    def __init__(self, roi: RoiConfig, shrink: int = 5, blackhat_kernel: int = 13,
                 blackhat_thresh: int = 45, abs_min: float = 0.028,
                 base_pct: float = 25.0, base_factor: float = 1.8,
                 confirm: int = 10, confirm_s: float = 0.5,
                 history: int = 80, warmup_frames: int = 20,
                 min_history: int = 30, occlusion_ratio: float = 0.65,
                 glare_v: int = 235, glare_s: int = 45, glare_skip: float = 0.55,
                 min_marked_ratio: float = 0.9,
                 # ---- v2 参数 ----
                 margin: int = 4, border_px: int = 3,
                 pad_v_min: int = 150, pad_s_max: int = 80,
                 diff_thr: float = 26.0, diff_k: float = 1.5, diff_thr_max: float = 45.0,
                 line_len_min: int = 3, line_len_max: int = 50,
                 line_w_min: float = 1.0, line_w_max: float = 7.0,
                 line_elong: float = 1.0, line_area_min: int = 5,
                 edge_max: float = 0.0, ink_ratio: float = 0.80, ink_abs_max: int = 160,
                 contact_dark: float = 0.14, contact_gain: float = 0.78,
                  verify_s: float = 0.6, evid_min: float = 0.0015,
                  release_s: float = 0.5,
                 evidence_decay: float = 0.01, recheck_s: float = 2.0,
                 unmark_on_loss: int = 0, require_contact: int = 1,
                 align: int = 0, pad_align: int = 1,
                 ecc_align: int = 1, ecc_cc_min: float = 0.25,
                 persist_frames: int = 5, quiet_s: float = 0.25,
                 recent_frames: int = 12,
                 # ---- 分级调度 / 性能参数 ----
                 idle_stride: int = 3, marked_stride: int = 3,
                 align_stride: int = 2, ecc_period_s: float = 1.0,
                 noise_period_s: float = 0.5, base_budget: int = 4,
                 keep_debug: int = 0,
                 # ---- 顺序门控（焊环行优先逐个通过） ----
                 order_gate: int = 1, candidate_ttl: float = 60.0,
                 order_col_dir: int = 1, order_stall_s: float = 3.0,
                 # ---- v3：接触/眩光/持续证据的稳健化 ----
                 contact_blob: float = 0.28, glare_blocks: int = 0,
                 ink_no_contact: int = 1, persist_dilate: int = 1,
                 align_px: int = 6, bh_delta: float = 25.0,
                 candidate_fresh_s: float = 2.0,
                 verify_grace_s: float = 1.0,
                 ink_lookahead: int = 6,
                 pad_inside: float = 0.50,
                 settle_frames: int = 5,
                 settle_tol: float = 6.0,
                 max_line_ratio: float = 1.15,
                 preink_mode: str = "off",
                 preink_abs_min: float = 0.018) -> None:
        self.roi = roi
        # 旧参数保留在签名里，避免已有配方加载时报“未知参数”
        self.shrink = int(shrink)
        self.blackhat_kernel = max(5, int(blackhat_kernel) | 1)
        self.blackhat_thresh = int(blackhat_thresh)
        self.abs_min = float(abs_min)
        self.base_pct = float(base_pct)
        self.base_factor = float(base_factor)
        self.confirm = int(confirm)
        self.confirm_s = float(confirm_s)
        self.warmup_frames = max(4, int(warmup_frames))
        self.min_history = int(min_history)
        self.occlusion_ratio = float(occlusion_ratio)
        self.glare_v = int(glare_v)
        self.glare_s = int(glare_s)
        self.glare_skip = float(glare_skip)
        self.min_marked_ratio = float(min_marked_ratio)

        self.margin = max(1, int(margin))
        self.border_px = max(1, int(border_px))
        self.pad_v_min = int(pad_v_min)
        self.pad_s_max = int(pad_s_max)
        self.diff_thr = float(diff_thr)
        self.diff_k = float(diff_k)
        self.diff_thr_max = float(diff_thr_max)
        self.line_len_min = max(3, int(line_len_min))
        self.line_len_max = max(self.line_len_min + 1, int(line_len_max))
        self.line_w_min = float(line_w_min)
        self.line_w_max = max(self.line_w_min + 0.1, float(line_w_max))
        self.line_elong = float(line_elong)
        self.line_area_min = max(2, int(line_area_min))
        self.edge_max = float(edge_max)
        self.ink_ratio = float(ink_ratio)
        self.ink_abs_max = int(ink_abs_max)
        self.contact_dark = float(contact_dark)
        self.contact_gain = float(contact_gain)
        self.verify_s = float(verify_s)
        self.release_s = max(0.0, float(release_s))
        self.evid_min = float(evid_min)
        self.evidence_decay = float(evidence_decay)
        self.recheck_s = float(recheck_s)
        self.unmark_on_loss = int(unmark_on_loss)
        self.require_contact = int(require_contact)
        self.align = int(align)
        self.pad_align = int(pad_align)
        self.ecc_align = int(ecc_align)
        self.ecc_cc_min = float(ecc_cc_min)
        self.persist_frames = max(2, int(persist_frames))
        self.quiet_s = float(quiet_s)
        self.recent_frames = max(4, int(recent_frames))

        # 分级调度：未接触/已标记的环不用每帧做全量差分，按状态抽帧；
        # contact/verify 仍保持每帧，避免改动时间窗与持续帧数的含义。
        self.idle_stride = max(1, int(idle_stride))
        self.marked_stride = max(1, int(marked_stride))
        self.align_stride = max(1, int(align_stride))
        self.ecc_period_s = max(0.0, float(ecc_period_s))
        self.noise_period_s = max(0.0, float(noise_period_s))
        self.base_budget = max(1, int(base_budget))
        self.keep_debug = int(keep_debug)
        self.preink_mode = str(preink_mode or "off").strip().lower()
        if self.preink_mode not in ("off", "review", "accept"):
            self.preink_mode = "off"
        self.preink_abs_min = float(preink_abs_min)

        self.rects = roi.ring_rects
        self.states = [
            RingState(r.name, r.extra.get("row", 0), r.extra.get("col", 0)) for r in roi.rings
        ]
        n = len(self.states)
        # 行优先顺序：按现场方向（每行从左到右或从右到左）逐个通过；
        # 先满足的环作为候选，轮到它才点亮。
        self.order_col_dir = -1 if int(order_col_dir) < 0 else 1
        self._order = sorted(
            range(n),
            key=lambda i: (self.states[i].row,
                           self.states[i].col * self.order_col_dir))
        self._order_pos_of = [0] * n
        for _pos, _idx in enumerate(self._order):
            self._order_pos_of[_idx] = _pos
        self._order_pos = 0
        self._candidate = [False] * n
        self._candidate_t = [-1e9] * n
        self._candidate_miss = [0] * n
        self._cand_score = [0.0] * n
        self.order_gate = int(order_gate)
        self.candidate_ttl = max(0.5, float(candidate_ttl))
        self.order_stall_s = max(0.5, float(order_stall_s))
        # v3：接触判据只看焊盘亮核里的“成块新暗区”；眩光帧不再直接作废；
        # 允许无接触但未遮挡时凭持续细线判定；证据累计前膨胀 1px 抗亚像素抖动。
        self.contact_blob = max(0.0, float(contact_blob))
        self.glare_blocks = int(glare_blocks)
        self.ink_no_contact = int(ink_no_contact)
        self.persist_dilate = int(persist_dilate)
        self.align_px = max(2, int(align_px))
        self.bh_delta = float(bh_delta)
        self.candidate_fresh_s = max(0.3, float(candidate_fresh_s))
        self.verify_grace_s = max(0.0, float(verify_grace_s))
        self.ink_lookahead = max(0, int(ink_lookahead))
        self.pad_inside = min(1.0, max(0.0, float(pad_inside)))
        self.settle_frames = max(2, int(settle_frames))
        self.settle_tol = max(0.5, float(settle_tol))
        self.max_line_ratio = max(0.5, float(max_line_ratio))
        self._backfill = [False] * n
        self._stall_since: float | None = None
        self._geom = []
        self._base: list[dict | None] = [None] * n
        self._noise = [6.0] * n
        self._glare_avg = [0.0] * n
        self._patches: list[deque] = [deque(maxlen=self.warmup_frames) for _ in range(n)]
        self._recent: list[deque] = [deque(maxlen=self.recent_frames) for _ in range(n)]
        self._recent_pmed: list[deque] = [deque(maxlen=self.recent_frames) for _ in range(n)]
        self._live: list[dict | None] = [None] * n
        self._evidence: list[np.ndarray | None] = [None] * n
        # 最近几帧线掩膜的面积/质心：判“笔还在画”还是“线已经停住”
        self._line_hist: list[deque] = [deque(maxlen=self.settle_frames)
                                        for _ in range(n)]
        self._state = ["idle"] * n
        self._contact_t = [0.0] * n
        self._verify_t = [0.0] * n
        self._last_contact_t = [-1e9] * n
        self._recheck_t = [0.0] * n
        self._recheck_miss = [0] * n
        # 诊断用（不影响判定）：最近一帧的当前图/差分/线掩膜
        self._last_cur: list[np.ndarray | None] = [None] * n
        self._last_base: list[np.ndarray | None] = [None] * n
        self._last_diff: list[np.ndarray | None] = [None] * n
        self._last_line: list[np.ndarray | None] = [None] * n
        self._last_pad: list[np.ndarray | None] = [None] * n
        self._last_raw: list[np.ndarray | None] = [None] * n
        self._dbg: list[dict] = [{} for _ in range(n)]
        # 结构元素预计算：黑帽/证据膨胀是逐环每帧调用的，避免重复分配。
        self._bh_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.blackhat_kernel, self.blackhat_kernel))
        self._evidence_kernel = _ELLIPSE3
        # 分级调度状态：对齐缓存、ECC/噪声节流
        self._frame_no = 0
        self._align_info: list[dict | None] = [None] * n
        self._align_fno = [-10 ** 9] * n
        self._last_ecc_t = [-1e9] * n
        self._noise_t = [-1e9] * n
        self._noise_budget = 0
        self._build_geometry()

    # ------------------------------------------------------------ 几何与掩膜
    def _build_geometry(self) -> None:
        W, H = self.roi.rect_size
        for i, r in enumerate(self.roi.rings):
            quad = np.asarray(r.quad, dtype=np.float32).reshape(-1, 1, 2)
            try:
                poly = cv2.perspectiveTransform(quad, self.roi.H_board).reshape(-1, 2)
            except cv2.error:
                self._geom.append(None)
                continue
            x0 = max(0, int(np.floor(poly[:, 0].min())) - self.margin)
            y0 = max(0, int(np.floor(poly[:, 1].min())) - self.margin)
            x1 = min(W, int(np.ceil(poly[:, 0].max())) + self.margin)
            y1 = min(H, int(np.ceil(poly[:, 1].max())) + self.margin)
            if x1 - x0 < 6 or y1 - y0 < 6:
                self._geom.append(None)
                continue
            poly_local = (poly - np.array([x0, y0], np.float32)).astype(np.float32)
            mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(mask, [np.int32(np.round(poly_local))], 255)
            self._geom.append({
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "shape": (y1 - y0, x1 - x0),
                "poly": mask > 0,
            })

    def _crop(self, img: np.ndarray, i: int):
        g = self._geom[i]
        if g is None:
            return None
        return img[g["y0"]:g["y1"], g["x0"]:g["x1"]]

    # ------------------------------------------------------------ 基线
    def _build_base(self, i: int, frames) -> dict | None:
        """由若干帧（gray, V, S, glare）算一张基线图与焊盘掩膜。"""
        g = self._geom[i]
        if g is None or not frames:
            return None
        patches = list(frames)
        # 优先用低眩光帧；再取较亮的一半（手/抹布压住时焊盘会变暗）
        good = [p for p in patches if p[3] <= 0.15]
        if len(good) < max(4, int(0.3 * len(patches))):
            good = patches
        poly = g["poly"]
        pmeds = [float(np.median(p[0][poly])) for p in good]
        if len(good) >= 6:
            order = np.argsort(np.asarray(pmeds))
            use = [good[j] for j in order[int(0.5 * len(order)):]]
        else:
            use = good
        arr = np.stack([p[0] for p in use], axis=0).astype(np.float32)
        base = np.median(arr, axis=0)
        v = np.median(np.stack([p[1] for p in use], axis=0), axis=0)
        s = np.median(np.stack([p[2] for p in use], axis=0), axis=0)
        pad = (v > self.pad_v_min) & (s < self.pad_s_max) & poly
        # 对齐统计必须用“未做闭运算/连通域过滤”的原始亮区：
        # _pad_align 在当前帧上用同一套阈值取最大亮块，两边口径一致，
        # 静止画面才能得到 s=1/dx=dy=0，不会因面积口径不同而反复重采样。
        raw_pad = pad.copy()
        if pad.sum() >= 0.15 * max(1, poly.sum()):
            pad_u8 = cv2.morphologyEx(pad.astype(np.uint8) * 255, cv2.MORPH_CLOSE,
                                      _ONES5)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(pad_u8, 8)
            if n > 1:
                # 焊盘常是“外圈 + 中心亮斑”两个分开的亮区；只留最大块会把
                # 画在中心亮斑上的短笔迹排除掉（R0C6 就是这种情况）。
                keep = np.zeros_like(pad)
                min_area = max(20, int(0.02 * poly.sum()))
                for k in range(1, n):
                    if int(stats[k, cv2.CC_STAT_AREA]) >= min_area:
                        keep |= (lab == k)
                if keep.any():
                    pad = keep
        else:
            pad = poly.copy()
        # 焊盘边界向内收一点，避免把焊盘自身的亮暗交界当成线
        er = max(1, self.border_px)
        core = cv2.erode(pad.astype(np.uint8), np.ones((2 * er + 1, 2 * er + 1), np.uint8))
        if core.sum() < 0.2 * max(1, pad.sum()):
            core = pad.astype(np.uint8)
        # 线证据的作用域：整块焊环多边形向内收 border_px，不依赖亮区是否完整。
        # 这样画在焊盘边缘/中心亮斑上的短笔迹也不会被“亮区掩膜”漏掉。
        poly_u8 = (poly.astype(np.uint8) * 255)
        region = cv2.erode(poly_u8, np.ones((2 * er + 1, 2 * er + 1), np.uint8)) > 127
        if region.sum() < 0.3 * max(1, poly.sum()):
            region = poly.copy()
        pmed = float(np.median(base[pad])) if pad.any() else float(np.median(base))
        # 85 分位对遮挡/阴影不敏感，用它做逐帧曝光增益，避免用“冻结的旧中位数”
        p85 = float(np.percentile(base[pad], 85)) if pad.any() else \
            float(np.percentile(base, 85))
        n0, _lab0, st0, c0 = cv2.connectedComponentsWithStats(
            raw_pad.astype(np.uint8), 8)
        if n0 > 1:
            k0 = 1 + int(np.argmax(st0[1:, cv2.CC_STAT_AREA]))
            pc = (float(c0[k0][0]), float(c0[k0][1]))
            pa = float(st0[k0, cv2.CC_STAT_AREA])
        else:
            ys, xs = np.nonzero(raw_pad)
            pc = (float(xs.mean()), float(ys.mean())) if len(xs) else (0.0, 0.0)
            pa = float(len(xs))
        gx = cv2.Sobel(base, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(base, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        # 基线自身的黑帽响应：当前帧黑帽减去它，才是“新出现的细暗线”。
        # 只比绝对黑帽会被曝光变化骗到——印刷暗记整体变暗时响应同样变大。
        bh = cv2.morphologyEx(np.clip(base, 0, 255).astype(np.uint8),
                              cv2.MORPH_BLACKHAT, self._bh_kernel)
        return {"base": base, "pad": pad, "core": core > 0, "region": region,
                "pad_c": pc, "pad_area": pa, "pmed": pmed, "p85": p85,
                "bh": bh, "grad": grad,
                "base_frames": len(use),
                "pad_ratio": float(pad.sum() / max(1, poly.sum()))}

    def _finalize_baseline(self, i: int) -> None:
        d = self._build_base(i, list(self._patches[i]))
        if d is None:
            return
        self._base[i] = d
        self._patches[i].clear()
        self._recent[i].clear()
        self._recent_pmed[i].clear()
        self._evidence[i] = None
        self._state[i] = "idle"
        self._noise[i] = 6.0
        self._apply_preink(i, d)

    def _apply_preink(self, i: int, d: dict | None) -> None:
        """工艺允许“解锁前已有线”时，在基线里做一次绝对线检查。

        ``preink_mode``：
        * off    —— 保持旧行为，不检查；
        * review —— 只记录/显示，不判完成，工人补画后仍走正常路径；
        * accept —— 直接按“已有线”计入完成（line_ratio 需达到 preink_abs_min）。
        """
        if self.preink_mode == "off" or d is None:
            return
        st = self.states[i]
        if st.marked:
            return
        bh = d.get("bh")
        region = d.get("region")
        pad = d.get("pad")
        if bh is None or region is None or pad is None:
            return
        mask = bh >= self.blackhat_thresh
        if not mask.any():
            return
        dt_region = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
        # 预画线是“基线里已经有的暗线”，它会把亮焊盘分成两半；
        # 不能再用“线必须落在亮核/pad 内”的过滤（新线路径才需要）。
        lines = self._filter_lines(mask, region, None, dt_region,
                                   relax=False, core=None, pad_mask=None,
                                   skip_dt_width=True)
        if not lines.any():
            return
        ratio = float(lines.sum()) / max(1, int(region.sum()))
        if ratio < self.preink_abs_min:
            return
        st.preink = True
        st.line_ratio = max(st.line_ratio, ratio)
        if self.preink_mode == "accept":
            st.marked = True
            st.marked_at = 0.0
            st.state = "preink"
            self._state[i] = "marked"
            self._recheck_t[i] = 0.0
            self._backfill[i] = False
        else:
            st.state = "preink_review"
        if self.keep_debug:
            self._dbg[i].update(preink=round(ratio, 4), preink_mode=self.preink_mode)

    def rebuild_baseline(self, frames) -> int:
        """用“解锁前的干净帧”重建每环基线，返回成功重建的环数。

        为什么必须重建：文件源从 0s 播放时，相机/工件还没就位，跟踪器从
        参考帧跳回第 0 帧会产生拖影，检测器却在这几帧里把基线建完了；
        之后所有差分都在和拖影比，细笔迹会被淹没。工步解锁瞬间（s4 前）
        工件已经摆好、焊环还没画线，最近这几十帧才是真正的“无墨参考”，
        等价于人工在 24s 截的那张参考图，但不需要写死任何时刻。

        ``frames`` 是完整矫正图（BGR）；内部按环裁剪并转 gray/V/S。
        """
        imgs = []
        for fr in frames:
            if fr is None:
                continue
            hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
            imgs.append((cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY),
                         hsv[:, :, 2].copy(), hsv[:, :, 1].copy()))
        if len(imgs) < 2:
            return 0
        ok = 0
        for i, g in enumerate(self._geom):
            if g is None:
                continue
            poly = g["poly"]
            pats = []
            for gray, v_ch, s_ch in imgs:
                cur = gray[g["y0"]:g["y1"], g["x0"]:g["x1"]]
                cur_v = v_ch[g["y0"]:g["y1"], g["x0"]:g["x1"]]
                cur_s = s_ch[g["y0"]:g["y1"], g["x0"]:g["x1"]]
                glare = float(((cur_v > self.glare_v) & (cur_s < self.glare_s)
                               & poly).sum() / max(1, poly.sum()))
                pats.append((cur, cur_v, cur_s, glare))
            d = self._build_base(i, pats)
            if d is None:
                continue
            self._base[i] = d
            self._apply_preink(i, d)
            ok += 1
        if ok:
            # 基线换了坐标系参考，旧证据/候选全部作废
            self.reset_evidence()
            for i in range(len(self._patches)):
                self._patches[i].clear()
                self._align_info[i] = None
                self._align_fno[i] = -10 ** 9
                self._last_ecc_t[i] = -1e9
                self._noise_t[i] = -1e9
                self._noise[i] = 6.0
        return ok

    # ------------------------------------------------------------ 线形过滤
    def _filter_lines(self, mask: np.ndarray, region: np.ndarray,
                      base_grad: np.ndarray | None = None,
                      dt_region: np.ndarray | None = None,
                      relax: bool = False,
                      core: np.ndarray | None = None,
                      pad_mask: np.ndarray | None = None,
                      skip_dt_width: bool = False) -> np.ndarray:
        """只保留“细、短/长均可、在焊环内部”的连通域。"""
        h, w = mask.shape
        keep = np.zeros_like(mask, dtype=bool)
        if not mask.any():
            return keep
        # 高眩光时笔迹更短更细，局部放宽最小面积/长度（只由调用方按眩光触发）
        area_min = max(2, self.line_area_min - (2 if relax else 0))
        len_min = max(2, self.line_len_min - (1 if relax else 0))
        # 到焊环内缩区域边界的距离：贴着边界的弧线直接丢掉。
        # region 在一次对齐内是静态的，距离变换由调用方缓存，避免每帧每环重算。
        if dt_region is None:
            dt_region = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        pad_diam = (float(np.sqrt(max(1.0, pad_mask.sum())))
                    if pad_mask is not None else 0.0)
        for k in range(1, n):
            x, y, bw, bh, area = stats[k]
            if area < area_min:
                continue
            length = float(max(bw, bh))
            if length < len_min or length > self.line_len_max:
                continue
            # 笔杆/笔尾横穿焊盘时长度会明显超过焊盘直径；工人笔迹不会。
            if pad_diam > 0 and length > self.max_line_ratio * pad_diam:
                continue
            thick = float(area) / max(1.0, length)
            if thick < self.line_w_min or thick > self.line_w_max:
                continue
            if float(max(bw, bh)) / max(1.0, float(min(bw, bh))) < self.line_elong:
                continue
            cx, cy = cent[k]
            ix, iy = int(round(cx)), int(round(cy))
            if not (0 <= ix < w and 0 <= iy < h) or not region[iy, ix]:
                continue
            # 笔迹的质心必须在焊盘亮核内：焊盘内环/外沿的高光边变化也会
            # 产生细暗线，但它们贴在边缘上，不是工人画在焊盘中心的线。
            if core is not None and core.any() and not core[iy, ix]:
                continue
            if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
                continue
            comp = lab[y:y + bh, x:x + bw] == k
            # 线连通域必须大部分落在焊盘亮区内：笔杆/笔尾横穿焊盘时
            # 质心可能在中心，但大部分像素在焊盘外，整条都会被这条挡掉。
            if pad_mask is not None and self.pad_inside > 0:
                inside = float((comp & pad_mask[y:y + bh, x:x + bw]).sum())
                if inside / max(1, area) < self.pad_inside:
                    continue
            dvals = dt_region[y:y + bh, x:x + bw][comp]
            if float(dvals.mean()) < 1.0:
                continue
            # 基线里本来就是强边缘的地方（焊盘圆环/凹槽）不算“新笔迹”；
            # 真笔迹画在平坦焊盘上，基线梯度低。
            if base_grad is not None and self.edge_max > 0:
                gvals = base_grad[y:y + bh, x:x + bw][comp]
                if float(np.median(gvals)) > self.edge_max:
                    continue
            # 连通域填满整个 bbox 时，裁剪后的 distanceTransform 没有零像素，
            # 会返回 FLT_MAX；旧路径因此直接判超宽。这里等价地提前跳过，
            # 免掉一次无意义的大数组距离变换。
            if comp.all():
                continue
            if not skip_dt_width:
                dt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3)
                if float(dt.max()) > self.line_w_max * 0.8:
                    continue
            keep[y:y + bh, x:x + bw] |= comp
        return keep

    def _evidence_line(self, line: np.ndarray | None) -> np.ndarray | None:
        """证据累计前把线掩膜膨胀 1px。

        跟踪/焊盘对齐有 1px 级残差，细线（1~2px）逐像素累计时每帧都会
        错开，5 帧持续永远攒不满；膨胀 1px 后允许整体抖动，但移动的笔尖
        在同一像素仍只停留 2~3 帧，过不了 persist_frames。
        """
        if line is None or not self.persist_dilate or not line.any():
            return line
        return cv2.dilate(line.astype(np.uint8), self._evidence_kernel) > 0

    def _settle_ok(self, i: int) -> bool:
        """线是否已经“停住”：最近几帧面积/质心基本不变。

        工人起笔/运笔时线在变长、质心在移动；笔尖停顿、笔杆横穿也会让
        线掩膜抖动。只有线停住（笔画完成、笔已离开）才允许点亮。
        """
        h = list(self._line_hist[i])
        if len(h) < self.settle_frames:
            return False
        # 线掩膜面积会因反光/阈值抖动 ±5px，不能用 max-min；改用前后半段
        # 中位数：面积“还在增长”或质心“还在移动”才判定为笔还在画。
        k = max(1, len(h) // 3)
        a0 = _median_small([v[0] for v in h[:k]])
        a1 = _median_small([v[0] for v in h[-k:]])
        if abs(a1 - a0) > self.settle_tol:
            return False
        c0x = _median_small([v[1] for v in h[:k]])
        c1x = _median_small([v[1] for v in h[-k:]])
        c0y = _median_small([v[2] for v in h[:k]])
        c1y = _median_small([v[2] for v in h[-k:]])
        if abs(c1x - c0x) > 2.5 or abs(c1y - c0y) > 2.5:
            return False
        return True

    def _align(self, base: np.ndarray, cur: np.ndarray) -> np.ndarray:
        """用相位相关补偿跟踪残差（可选）。"""
        if not self.align:
            return cur
        try:
            win = cv2.createHanningWindow((cur.shape[1], cur.shape[0]), cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate(base.astype(np.float32),
                                                cur.astype(np.float32), win)
            if resp > 0.08 and abs(dx) <= 3.0 and abs(dy) <= 3.0:
                M = np.float32([[1, 0, -dx], [0, 1, -dy]])
                return cv2.warpAffine(cur, M, (cur.shape[1], cur.shape[0]),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE)
        except cv2.error:
            pass
        return cur

    def _warp_info(self, info: dict, M: np.ndarray, inverse: bool = False) -> dict:
        """把基线字典里的所有图/掩膜按同一个变换重采样。"""
        flags = cv2.INTER_LINEAR | (cv2.WARP_INVERSE_MAP if inverse else 0)
        flags_nn = cv2.INTER_NEAREST | (cv2.WARP_INVERSE_MAP if inverse else 0)
        out = dict(info)
        # pad_mask 是按旧 pad 膨胀出来的缓存，平移后必须由调用方重新生成
        out.pop("pad_mask", None)
        base = info["base"]
        h, w = base.shape
        out["base"] = cv2.warpAffine(base, M, (w, h), flags=flags,
                                     borderMode=cv2.BORDER_REPLICATE)
        out["grad"] = cv2.warpAffine(info["grad"], M, (w, h), flags=flags,
                                     borderMode=cv2.BORDER_REPLICATE)
        if "bh" in info:
            out["bh"] = cv2.warpAffine(info["bh"], M, (w, h), flags=flags,
                                       borderMode=cv2.BORDER_REPLICATE)
        # core 用于接触判据（焊盘亮核内成块新暗区），必须一起重采样
        out.pop("dt_region", None)
        for key in ("pad", "region", "core"):
            mask = (info[key].astype(np.uint8) * 255)
            out[key] = cv2.warpAffine(mask, M, (w, h), flags=flags_nn) > 127
        return out

    def _pad_align(self, i: int, cur: np.ndarray, cur_v: np.ndarray, cur_s: np.ndarray,
                   poly: np.ndarray, info: dict, refine: bool = False) -> dict:
        """用**梯度模板匹配**把基线平移到当前帧（整数像素）。

        旧版用焊盘亮区的质心/面积做缩放平移：焊环框里模块的亮银面往往
        比焊盘更大更亮，质心会锁到模块边框上，把基线平移 10+ 像素；
        静止画面也会因亚像素插值在印刷圆环强边上留下 1px 残差，被当成
        新细线（24s 参考帧上误标 12 环）。梯度域对曝光变化不敏感，
        TM_CCOEFF_NORMED 的峰值就是焊盘/模块印刷结构的真实位移；
        只做整数平移，不做插值，静止帧 dx=dy=0 时直接返回原基线。
        """
        if not self.pad_align or info is None:
            return info
        base_grad = info.get("grad")
        if base_grad is None or base_grad.size == 0:
            return info
        try:
            gx = cv2.Sobel(cur.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(cur.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            cur_grad = cv2.magnitude(gx, gy)
            r = max(2, int(self.align_px))
            img = cv2.copyMakeBorder(cur_grad, r, r, r, r, cv2.BORDER_REPLICATE)
            res = cv2.matchTemplate(img, base_grad, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score < 0.25:
                return info
            # 零位移先验：静止画面里噪声可能把峰值挤到 ±1px，随后的
            # warpAffine 会在所有强边上留残差，被当成新细线。零位移分数
            # 与峰值相差很小时优先不动。
            if float(res[r, r]) >= score - 0.02:
                return info
            dx, dy = loc[0] - r, loc[1] - r
        except cv2.error:
            return info
        if dx == 0 and dy == 0:
            return info
        M = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
        try:
            al = self._warp_info(info, M, inverse=False)
        except cv2.error:
            return info
        if al["pad"].sum() < 0.4 * max(1, info["pad"].sum()):
            return info
        return al

    # ------------------------------------------------------------ 状态管理
    def reset(self) -> None:
        """换轮次：清空基线、证据和状态。"""
        for i in range(len(self.states)):
            self._patches[i].clear()
            self._recent[i].clear()
            self._recent_pmed[i].clear()
            self._live[i] = None
            self._base[i] = None
            self._evidence[i] = None
            self._line_hist[i].clear()
            self._noise[i] = 6.0
            self._glare_avg[i] = 0.0
            self._align_info[i] = None
            self._align_fno[i] = -10 ** 9
            self._last_ecc_t[i] = -1e9
            self._noise_t[i] = -1e9
            self._state[i] = "idle"
            self._contact_t[i] = 0.0
            self._verify_t[i] = 0.0
            self._last_contact_t[i] = -1e9
            self._recheck_t[i] = 0.0
            self._recheck_miss[i] = 0
            st = self.states[i]
            st.marked = False
            st.backfill = False
            st.preink = False
            st.marked_at = 0.0
            st.line_ratio = 0.0
            st.dark_ratio = 0.0
            st.state = "idle"
            st.contact = False
            st.glare = 0.0
        self._order_pos = 0
        self._candidate = [False] * len(self.states)
        self._candidate_t = [-1e9] * len(self.states)
        self._candidate_miss = [0] * len(self.states)
        self._cand_score = [0.0] * len(self.states)
        self._backfill = [False] * len(self.states)
        self._stall_since = None

    def reset_evidence(self) -> None:
        """只清完成证据，保留解锁前已采到的基线（关键修复）。"""
        for i in range(len(self.states)):
            self._live[i] = None
            self._recent_pmed[i].clear()
            self._evidence[i] = None
            self._line_hist[i].clear()
            self._state[i] = "idle"
            self._contact_t[i] = 0.0
            self._verify_t[i] = 0.0
            self._last_contact_t[i] = -1e9
            self._recheck_t[i] = 0.0
            self._recheck_miss[i] = 0
            st = self.states[i]
            st.marked = False
            st.backfill = False
            st.preink = False
            st.marked_at = 0.0
            st.line_ratio = 0.0
            st.dark_ratio = 0.0
            st.state = "idle"
            st.contact = False
            st.glare = 0.0
            self._glare_avg[i] = 0.0
        self._order_pos = 0
        self._candidate = [False] * len(self.states)
        self._candidate_t = [-1e9] * len(self.states)
        self._candidate_miss = [0] * len(self.states)
        self._cand_score = [0.0] * len(self.states)
        self._backfill = [False] * len(self.states)
        self._stall_since = None
        # 基线还在：重新应用“预画线”判定，避免 reset_evidence 把 accept 结果清掉
        if self.preink_mode != "off":
            for i in range(len(self.states)):
                self._apply_preink(i, self._base[i])

    # ------------------------------------------------------------ 分级调度
    def _sample_due(self, i: int, stage: str, fno: int, t: float) -> bool:
        """本帧是否轮到处理这个环；contact/verify 始终每帧。"""
        if stage in ("contact", "verify", "candidate"):
            return True
        if stage == "marked":
            if t - self._recheck_t[i] >= self.recheck_s:
                return True
            stride = self.marked_stride
            return (fno % stride) == (i % stride)
        if not self.require_contact:      # 无接触模式依赖每帧线证据
            return True
        stride = self.idle_stride
        return (fno % stride) == (i % stride)

    def _full_due(self, i: int, stage: str, t: float) -> bool:
        """本帧是否需要做差分 + 线形过滤（重活）。"""
        if stage in ("verify", "candidate"):
            return True
        if stage == "marked":
            return t - self._recheck_t[i] >= self.recheck_s
        if stage == "idle":
            if not self.require_contact:
                return True
            return t - self._noise_t[i] >= self.noise_period_s
        return False                      # contact 只判断接触，不做差分

    # ------------------------------------------------------------ 主更新
    def update(self, rect_bgr: np.ndarray, t: float = 0.0,
               gray: np.ndarray | None = None, hsv: np.ndarray | None = None,
               active: bool = True) -> list[RingState]:
        if gray is None:
            gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
        if hsv is None:
            hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
        v_ch, s_ch = hsv[:, :, 2], hsv[:, :, 1]
        self._frame_no += 1
        fno = self._frame_no
        base_done = 0
        self._noise_budget = 2            # 每帧最多几个空闲环做噪声学习
        self._consume_order(t)

        for i, g in enumerate(self._geom):
            if g is None:
                continue
            st = self.states[i]
            # 非本工步时，基线已经建好就没必要再逐环做差分/线形过滤；
            # 这一步以前每帧都跑 52 环，是主页检测卡顿的主要来源之一。
            if (not active) and self._base[i] is not None:
                st.line_ratio = 0.0
                st.dark_ratio = 0.0
                st.contact = False
                st.state = "idle"
                st.glare = 0.0
                self._state[i] = "idle"
                self._evidence[i] = None
                self._align_info[i] = None
                continue
            # unmark_on_loss=0 时标记后不会再撤销，复查没有判定意义；
            # 跳过已标记环的逐帧差分，能把后半段（大部分环已画完）的
            # 计算量直接降下来，不改变任何标记时刻。
            if st.marked and not self.unmark_on_loss:
                st.state = "marked"
                continue


            cur = gray[g["y0"]:g["y1"], g["x0"]:g["x1"]]
            cur_v = v_ch[g["y0"]:g["y1"], g["x0"]:g["x1"]]
            cur_s = s_ch[g["y0"]:g["y1"], g["x0"]:g["x1"]]
            poly = g["poly"]
            glare_mask = (cur_v > self.glare_v) & (cur_s < self.glare_s) & poly
            glare = float(glare_mask.sum() / max(1, poly.sum()))
            st.glare = glare

            # ---- 基线采集（解锁前也在跑，解锁时只清证据不清基线）。
            # 完成动作按 base_budget 摊到多帧，避免 52 个环在同一帧集中建基线。
            if self._base[i] is None:
                if (glare <= self.glare_skip
                        and len(self._patches[i]) < self._patches[i].maxlen):
                    self._patches[i].append((cur.copy(), cur_v.copy(), cur_s.copy(), glare))
                if (len(self._patches[i]) >= self._patches[i].maxlen
                        and base_done < self.base_budget):
                    self._finalize_baseline(i)
                    base_done += 1
                st.line_ratio = 0.0
                continue

            stage = "marked" if st.marked else self._state[i]
            if not self._sample_due(i, stage, fno, t):
                continue
            full = self._full_due(i, stage, t)
            if stage == "idle" and full and self.require_contact:
                if self._noise_budget > 0:
                    self._noise_budget -= 1
                else:
                    full = False

            info = self._base[i]
            if cur.shape != info["base"].shape:
                continue
            if full:
                refine = (stage in ("verify", "marked") and
                          t - self._last_ecc_t[i] >=
                          (self.recheck_s if stage == "marked" else self.ecc_period_s))
                if (fno - self._align_fno[i] < self.align_stride
                        and self._align_info[i] is not None):
                    info = self._align_info[i]
                else:
                    info = self._pad_align(i, cur, cur_v, cur_s, poly, info,
                                           refine=refine)
                    self._align_info[i] = info
                    self._align_fno[i] = fno
                    if refine:
                        self._last_ecc_t[i] = t
            pad = info["pad"]
            region = info["region"]
            pmed0 = info["pmed"]
            if not pad.any() or not region.any():
                continue
            # 线必须大部分在焊盘亮区（外扩 2px）内，挡笔杆/笔尾横穿。
            # pad 在一次对齐内是静态的，膨胀结果缓存进 info，不必每帧每环重算。
            pad_mask = info.get("pad_mask")
            if pad_mask is None:
                pad_mask = cv2.dilate(pad.astype(np.uint8), _ONES5) > 0
                info["pad_mask"] = pad_mask

            # 85 分位用于逐帧曝光增益；中位数只被未使用的 _recent_pmed 保留，
            # 这里不再白算一次分位数（检测判据不依赖它）。
            cur_p85 = float(_u8_quantiles(cur[pad], (85.0,))[0])
            cur_pmed = 0.0
            # 曝光增益用焊盘亮区 85 分位逐帧估计。旧版用“最近非接触帧中位数”，
            # 一旦误判接触就停止更新，现场变暗后参考亮度永久冻结，dark_frac
            # 越来越大，接触再也退不出来（R0C10/R1C12 卡 20 多秒的根因）。
            base_p85 = float(info.get("p85", pmed0))
            gain = cur_p85 / max(1.0, base_p85)
            expected_pmed = pmed0 * gain
            # 接触/遮挡：只看焊盘亮核内“比当前曝光预期明显变暗”的成块区域。
            # 焊环框覆盖了模块黑边/印刷暗记，旧版在整块多边形上数暗像素，
            # 光照稍变就恒 >14%，把“没人碰”误判成“一直被手压着”。
            expected_full = info["base"].astype(np.float32) * gain
            pad_core = info.get("core")
            if pad_core is None or not pad_core.any():
                pad_core = pad
            dark_new = (cur < 0.70 * expected_full) & pad_core & (expected_full > 60.0)
            dark_frac = float(dark_new.sum() / max(1, pad_core.sum()))
            st.dark_ratio = dark_frac
            # 只有面积已经过线才做连通域（每帧 52 环都做会明显拖慢主循环）
            occ_cc = 1.0 if self.contact_blob <= 0 else 0.0
            if (self.contact_blob > 0 and dark_frac >= self.contact_dark
                    and dark_new.any()):
                ncc, _lab, stats, _cent = cv2.connectedComponentsWithStats(
                    dark_new.astype(np.uint8), 8)
                if ncc > 1:
                    occ_cc = float(stats[1:, cv2.CC_STAT_AREA].max()
                                   / max(1, pad_core.sum()))
            # 高眩光环：反光把笔迹压得很淡，局部放宽线形过滤/差分阈值。
            # 用瞬时眩光参与判断，避免 EMA 还没升上来时漏掉强反光帧。
            self._glare_avg[i] = 0.9 * self._glare_avg[i] + 0.1 * glare
            high_glare = max(self._glare_avg[i], glare) > 0.25
            coherent = occ_cc >= self.contact_blob if self.contact_blob > 0 else True
            contact = ((dark_frac >= self.contact_dark and coherent)
                       or (gain < self.contact_gain))
            # 眩光不再直接作废证据：镜面高光只会让像素更亮，不可能凭空
            # 造出“绝对暗”的笔迹；真正危险的是曝光跳变（gain 越界）。
            glare_ok = (glare <= self.glare_skip) if self.glare_blocks else True
            if high_glare and self.glare_blocks:
                glare_ok = glare <= min(0.85, self.glare_skip + 0.15)
            valid = glare_ok and (0.45 <= gain <= 2.20)
            st.contact = bool(contact)

            # 空闲且无接触：记下最近帧，等真正接触时用它们做“接触前基线”
            if valid and (not contact) and (not st.marked) and self._state[i] == "idle":
                self._recent[i].append((cur.copy(), cur_v.copy(), cur_s.copy(), glare))
                self._recent_pmed[i].append(cur_pmed)

            line = None
            score = 0.0
            dt = None
            if full:
                base = info["base"]
                base_grad = info.get("grad")
                dt = info.get("dt_region")
                if dt is None:
                    dt = cv2.distanceTransform(region.astype(np.uint8),
                                               cv2.DIST_L2, 3)
                    info["dt_region"] = dt
                # ---- 证据：基线差分 + 线形过滤
                cur_use = cur if self.pad_align else self._align(base, cur)
                cur_use = cur_use.astype(np.float32) / max(0.55, gain)
                diff = base - cur_use
                thr = min(max(self.diff_thr, self.diff_k * self._noise[i]),
                          self.diff_thr_max)
                if high_glare:
                    thr = min(thr, max(12.0, self.diff_thr * 0.7))
                raw = (diff > thr) & region
                # 黑墨必须是“绝对暗”，不能只是“比基线暗”：高光/反光消失后
                # 焊盘只是回到正常灰度，不应被当成笔迹。基线在该处也要是亮区，
                # 这样黑色塑料/背景不会因为“本来就暗”被当成墨迹。
                ink_cap = self.ink_abs_max
                ink_ratio = self.ink_ratio
                if high_glare:
                    # 反光把黑线抬亮：高眩光环允许更亮的“墨迹”上限
                    ink_cap = min(240, int(self.ink_abs_max * 1.5))
                    ink_ratio = self.ink_ratio + 0.12
                ink_limit = min(float(ink_cap), ink_ratio * expected_pmed)
                if high_glare:
                    # 强反光下绝对上限 160 会把真笔迹全部挡掉（实测 66s 的
                    # R1C10/R2C3 线在 160~224），按当前焊盘亮度的 90% 兜底。
                    ink_limit = max(ink_limit, 0.90 * expected_pmed)
                bright_min = max(80.0, 0.55 * expected_pmed)
                raw &= (cur < ink_limit) & (base > bright_min)
                if glare > 0.10:
                    raw &= ~glare_mask
                # v3：细暗线先验。高光消失、印刷暗记发暗、反光变化都会在
                # 基线差分里形成“大块暗区”，真笔迹却是 1~2px 细暗线；
                # 黑帽只对细暗结构响应，把它并进候选可救回被大块差分淹没
                # 的短笔迹（66s 参考帧上 5 个漏检环 + 另外 4 个弱线环）。
                bh = cv2.morphologyEx(
                    cur, cv2.MORPH_BLACKHAT, self._bh_kernel)
                bh0 = info.get("bh")
                if bh0 is not None:
                    # 相对基线黑帽的增量：静态印刷暗记/曝光变化两者同向变化，
                    # 相减抵消；真正新画上去的细线只出现在当前帧。
                    # 基线黑帽要乘曝光增益再相减，否则整体变亮 10% 就会让
                    # 每个环的印刷暗记都“多出” 10~20 的假增量。
                    bh_gain = (bh.astype(np.float32)
                               - bh0.astype(np.float32) * gain)
                else:
                    bh_gain = bh.astype(np.float32)
                bh_ink = ((bh > self.blackhat_thresh)
                          & (bh_gain > self.bh_delta)
                          & (diff > max(10.0, 0.45 * thr))
                          & (cur < 0.97 * expected_full)
                          & (expected_full > 60.0)
                          & region)
                if glare > 0.10:
                    bh_ink &= ~glare_mask
                raw |= bh_ink
                line = self._filter_lines(raw, region, base_grad, dt,
                                          relax=high_glare,
                                          core=info.get("core"),
                                          pad_mask=pad_mask)
                if self.keep_debug:
                    self._last_base[i] = base
                    self._last_cur[i] = cur_use.copy()
                    self._last_diff[i] = diff
                    self._last_line[i] = line
                    self._last_pad[i] = pad
                    self._last_raw[i] = raw
                score = float(line.sum() / max(1, region.sum()))
                st.line_ratio = score
                if stage == "verify":
                    if line is not None and line.any():
                        _ys, _xs = np.nonzero(line)
                        _area = int(line.sum())
                        self._line_hist[i].append(
                            (_area, float(_xs.mean()), float(_ys.mean())))
                    else:
                        self._line_hist[i].append((0, 0.0, 0.0))
                if self.keep_debug:
                    self._dbg[i] = {"stage": stage, "line": int(line.sum()),
                                    "score": round(score, 4), "valid": int(valid),
                                    "contact": int(contact), "gain": round(gain, 2),
                                    "glare": round(glare, 2), "full": int(full)}

            # ---- 顺序候选：沿用验证阶段的逐像素持续证据；真线保留，伪笔划衰减清除
            if stage == "candidate":
                # 候选阶段如果笔/手又压上来，立刻作废：笔还在焊盘上时
                # 继续累计证据会把“笔尖停留”当成“留下笔迹”，这是提前
                # 确认的主要通道。必须等 contact 结束、重新 verify。
                if contact:
                    self._candidate[i] = False
                    self._cand_score[i] = 0.0
                    self._candidate_miss[i] = 0
                    self._evidence[i] = None
                    self._line_hist[i].clear()
                    self._state[i] = "contact"
                    self._contact_t[i] = t
                    self._last_contact_t[i] = t
                    st.state = "contact"
                    st.line_ratio = 0.0
                    continue
                ev = self._evidence[i]
                if ev is None:
                    ev = np.zeros_like(line, dtype=np.float32)
                if valid:
                    line_ev = self._evidence_line(line)
                    ev = np.where(line_ev, np.minimum(ev + 1.0, 20.0),
                                  np.maximum(0.0, ev - 1.0))
                self._evidence[i] = ev
                if line is not None:
                    if line.any():
                        _ys, _xs = np.nonzero(line)
                        self._line_hist[i].append(
                            (int(line.sum()), float(_xs.mean()), float(_ys.mean())))
                    else:
                        self._line_hist[i].append((0, 0.0, 0.0))
                persistent = ev >= float(self.persist_frames)
                ev_score = float(persistent.sum() / max(1, region.sum()))
                self._cand_score[i] = ev_score
                if self.keep_debug:
                    self._dbg[i].update(ev=round(ev_score, 4),
                                        persistent=int(persistent.sum()),
                                        state="candidate")
                # 刷新候选时间必须看“持续证据”，不能只看当前帧的 line 分数：
                # 光照突变时单帧 line 只闪一下，持续证据已经衰减，游标到达时
                # 仍会把它当成有效候选点亮（44s 行 1 未画线却全部 marked 的根因）。
                if ev_score >= self.evid_min:
                    self._candidate_t[i] = t
                    self._candidate_miss[i] = 0
                elif valid:
                    self._candidate_miss[i] += 1
                    if self._candidate_miss[i] >= 300:
                        self._candidate[i] = False
                        self._candidate_miss[i] = 0
                        self._state[i] = "idle"
                        self._evidence[i] = None
                        self._cand_score[i] = 0.0
                        st.state = "idle"
                st.line_ratio = ev_score
                st.state = "candidate"
                continue

            # ---- 已标记：定期复查，线消失且无新接触则撤销
            if stage == "marked":
                if contact:
                    self._recheck_t[i] = t
                    st.state = "marked"
                    continue
                if full and valid and (t - self._recheck_t[i] >= self.recheck_s):
                    if score < max(0.002, self.evid_min * 0.35):
                        self._recheck_miss[i] += 1
                        if self._recheck_miss[i] >= 2 and self.unmark_on_loss:
                            st.marked = False
                            st.backfill = False
                            st.state = "idle"
                            self._state[i] = "idle"
                            self._evidence[i] = None
                            self._live[i] = None
                            self._recheck_miss[i] = 0
                    else:
                        self._recheck_miss[i] = 0
                    self._recheck_t[i] = t
                st.state = "marked" if st.marked else "idle"
                continue

            # ---- 接触：手/笔压住焊环，冻结证据；用最近的接触前帧重建基线
            if contact:
                if stage != "contact":
                    if len(self._recent[i]) >= 4:
                        self._live[i] = self._build_base(i, list(self._recent[i]))
                    else:
                        self._live[i] = None
                    self._recent[i].clear()
                    self._recent_pmed[i].clear()
                    self._state[i] = "contact"
                    self._contact_t[i] = t
                    self._evidence[i] = None
                    self._line_hist[i].clear()
                self._last_contact_t[i] = t
                st.state = "contact"
                continue

            # ---- 接触结束 -> 先静默一段时间，再开始累计证据
            if stage == "contact":
                self._state[i] = "verify"
                self._verify_t[i] = t
                self._evidence[i] = None
                self._line_hist[i].clear()
                st.state = "verify"
                continue

            if stage == "verify":
                if not valid or line is None:
                    st.state = "verify"
                    continue
                if t - self._verify_t[i] < self.quiet_s:
                    st.state = "verify"
                    continue
                ev = self._evidence[i]
                if ev is None:
                    ev = np.zeros_like(line, dtype=np.float32)
                # 逐像素持续计数：移动的笔在每个像素只停 1~3 帧，计数上不去；
                # 真正画上去的线会一直停在同一批像素上。膨胀 1px 容忍对齐抖动。
                line_ev = self._evidence_line(line)
                ev = np.where(line_ev, ev + 1.0, np.maximum(0.0, ev - 1.0))
                self._evidence[i] = ev
                persistent = ev >= float(self.persist_frames)
                ev_score = float(persistent.sum() / max(1, region.sum()))
                if self.keep_debug:
                    self._dbg[i].update(ev=round(ev_score, 4),
                                        persistent=int(persistent.sum()),
                                        state="verify")
                st.line_ratio = ev_score
                if t - self._verify_t[i] >= self.quiet_s + self.verify_s:
                    high_glare = max(self._glare_avg[i], glare) > 0.25
                    ok_lines = self._filter_lines(persistent, region,
                                                  info.get("grad"), dt,
                                                  relax=high_glare,
                                                  core=info.get("core"),
                                          pad_mask=pad_mask)
                    ev_need = self.evid_min * (0.6 if high_glare else 1.0)
                    if (ev_score >= ev_need and ok_lines.any()
                            and self._settle_ok(i)
                            and (t - self._last_contact_t[i]) >= self.release_s):
                        if self._backfill[i]:
                            # 工人回头补做：不再受顺序游标限制，直接补上
                            st.marked = True
                            st.backfill = False
                            st.marked_at = t
                            st.state = "marked"
                            self._state[i] = "marked"
                            self._backfill[i] = False
                            self._recheck_t[i] = t
                            self._recheck_miss[i] = 0
                        elif self.order_gate:
                            self._candidate[i] = True
                            self._candidate_t[i] = t
                            # 刚由 verify 升级的候选还没有跑过 candidate 分支，
                            # _cand_score 仍是 0；不写进来的话 _consume_order
                            # 会在同一帧把它当“无证据幽灵”丢掉，游标永远过不去。
                            self._cand_score[i] = ev_score
                            self._state[i] = "candidate"
                            st.state = "candidate"
                            st.line_ratio = ev_score
                        else:
                            st.marked = True
                            st.marked_at = t
                            st.state = "marked"
                            self._state[i] = "marked"
                            self._recheck_t[i] = t
                            self._recheck_miss[i] = 0
                    else:
                        # 证据断 1~2 帧很常见（反光/曝光抖动）。旧版到点即清零
                        # 重来，R3C0 就这样在“差一点”之间循环到视频结束。
                        # 给一个宽限期：过了检查点仍每帧复查，宽限期结束才清零。
                        if t - self._verify_t[i] >= (self.quiet_s + self.verify_s
                                                     + self.verify_grace_s):
                            self._state[i] = "idle"
                            self._evidence[i] = None
                            self._line_hist[i].clear()
                            self._live[i] = None
                            st.state = "idle"
                continue

            # ---- 无接触时：学噪声；若焊盘未被遮挡且出现稳定新细线，也可进入验证
            if full and valid and self._state[i] == "idle":
                mad = float(np.percentile(np.abs(cur_use[pad] - base[pad]), 25))
                self._noise[i] = min(12.0, 0.95 * self._noise[i] +
                                     0.05 * max(4.0, 1.4826 * mad))
                self._noise_t[i] = t
                # 细笔尖只压住焊盘一小块，dark_frac 到不了 contact_dark，
                # 旧状态机就永远不进 verify（R1C10 直到 74s 被吸尘管碰到
                # 才第一次 contact）。这里允许“未遮挡 + 已出现新细线”进入
                # 验证：后续仍要 quiet_s+verify_s 内逐像素持续存在，移动的笔
                # 尖/阴影过不了；require_contact=0 时代那种 5 秒误标 45 环
                # 是因为单帧 score 一过就标记，和这条路径不是一回事。
                # 只放行顺序游标附近的环：远处环的“证据”多半是光照瞬变，
                # 让它们提前几十秒进 verify 既费 CPU 又容易在游标到达时误点亮。
                near = (not self.order_gate or self._backfill[i]
                        or self._order_pos_of[i] <= self._order_pos
                        + self.ink_lookahead)
                if (self.ink_no_contact and near and not contact
                        and line is not None
                        and score >= max(self.evid_min,
                                        4.0 / max(1, region.sum()))):
                    self._state[i] = "verify"
                    self._verify_t[i] = t
                    self._evidence[i] = None
                    self._line_hist[i].clear()
                    st.state = "verify"
                    st.line_ratio = score
                    continue
                if not self.require_contact and score >= self.evid_min:
                    self._state[i] = "verify"
                    self._verify_t[i] = t
                    self._evidence[i] = line.astype(np.float32)
                    self._line_hist[i].clear()
            st.state = self._state[i]

        self._consume_order(t)
        return self.states

    # ------------------------------------------------------------ 顺序门控
    def _consume_order(self, t: float) -> None:
        """按行优先顺序点亮候选；过期候选（多为笔划误触）丢弃。"""
        if not self.order_gate:
            return
        n = len(self._order)
        while self._order_pos < n:
            i = self._order[self._order_pos]
            if self._candidate[i]:
                # 点亮前必须仍有持续线证据：候选可能是几十秒前光照瞬变
                # 留下的幽灵，游标轮到时证据早就没了，不能直接通过。
                if self._cand_score[i] < self.evid_min * 0.6:
                    self._candidate[i] = False
                    self._state[i] = "idle"
                    self._evidence[i] = None
                    self._cand_score[i] = 0.0
                    self.states[i].state = "idle"
                    self.states[i].line_ratio = 0.0
                    break
                if t - self._candidate_t[i] > self.candidate_ttl:
                    self._candidate[i] = False
                    self._state[i] = "idle"
                    self._evidence[i] = None
                    self.states[i].state = "idle"
                    break
                if t - self._candidate_t[i] > self.candidate_fresh_s:
                    # 候选证据早已消失（多为解锁瞬间的瞬态假线），不能因为
                    # 游标几十秒后才轮到它就直接点亮；丢掉候选、让游标等真线。
                    # 真线的候选每帧都会刷新 _candidate_t，不会被这条规则误伤。
                    self._candidate[i] = False
                    self._state[i] = "idle"
                    self._evidence[i] = None
                    self.states[i].state = "idle"
                    self.states[i].line_ratio = 0.0
                    break
                st = self.states[i]
                # 顺序门控不能只看“候选证据还在”：笔/手仍压着环、或刚离开
                # 还没超过 release_s、线还在动，都不允许点亮。
                if st.contact or (t - self._last_contact_t[i]) < self.release_s:
                    break
                if not self._settle_ok(i):
                    break
                st.marked = True
                st.backfill = False
                # marked_at 用“确认时刻”，不是候选首次出现的时刻；否则 HUD/
                # 追溯会把笔还在环上的时间显示成完成时间。
                st.marked_at = t
                st.state = "marked"
                self._state[i] = "marked"
                self._candidate[i] = False
                self._candidate_miss[i] = 0
                self._recheck_t[i] = t
                self._recheck_miss[i] = 0
                self._order_pos += 1
                self._stall_since = None
                continue

            # 当前环没候选：若后面的环已经有候选、或已经点亮（工人已经
            # 画到后面），超过 order_stall_s 就把当前环标成“待补做”，游标
            # 前进，避免死等。只看候选会漏掉“后面的环早已 marked、当前环
            # 是唯一缺口”的情况，游标会一直卡到视频结束。
            if self._stall_since is None:
                self._stall_since = t
            later = any(self._candidate[self._order[j]]
                        or self.states[self._order[j]].marked
                        for j in range(self._order_pos + 1, n))
            if later and t - self._stall_since >= self.order_stall_s:
                st = self.states[i]
                st.backfill = True
                st.state = "backfill"
                self._backfill[i] = True
                # 不重置检测状态/证据：让这个环继续走 contact/verify，
                # 真线一旦验证成功，verify 分支会按“补做”直接补上。
                self._stall_since = None
                self._order_pos += 1
                continue
            break

    @property
    def marked_count(self) -> int:
        return sum(1 for s in self.states if s.marked)

    @property
    def preink_count(self) -> int:
        return sum(1 for s in self.states if s.preink)

    @property
    def waiting_ring(self) -> str:
        """顺序门控当前等待的环（UI 提示用）。"""
        if not self.order_gate or self._order_pos >= len(self._order):
            return ""
        return self.states[self._order[self._order_pos]].name

    @property
    def backfill_names(self) -> list:
        """已跳过、等工人回头补做的环。"""
        return [s.name for i, s in enumerate(self.states)
                if self._backfill[i] and not s.marked]

    @property
    def ratio(self) -> float:
        return self.marked_count / max(1, len(self.states))

    @property
    def done(self) -> bool:
        return self.ratio >= self.min_marked_ratio

    @property
    def row_counts(self) -> list[int]:
        out = [0] * self.roi.ring_rows
        for s in self.states:
            if s.marked and 0 <= s.row < len(out):
                out[s.row] += 1
        return out


# ----------------------------------------------------------------- 工序4 吸尘
class DustCoverageDetector:
    """吸尘清扫 v3：**分区清扫面 + 吸嘴扫掠 + 接触门控**。

    与 v2 的区别
    ------------
    1. 判定面积不再是一整幅矫正图：用 ``vacuum_surface``（缺省=整幅）扣除
       ``vacuum_keepout``，再按 ``zone_rows × zone_cols`` 分区统计。
    2. 作用点不再取"手套最低点"：在稳像参考视图里用 ``NozzleTarget`` 找
       黄黑吸嘴口（PCA 轴线 + 宽度 + 置信度），再映射到矫正图坐标。
    3. 足迹从"圆盘"改成"扫掠胶囊"：相邻两帧吸嘴口之间画粗线 + 两端圆，
       快速移动不留条纹，慢速移动不会把整块板刷红。
    4. 只有"吸嘴在清扫面内 + 局部帧差有运动 + 置信度足够"才计数；
       原地驻留超过 ``dwell_cap_s`` 后停止累加，防止停在一个点刷满。
    5. 完成判据改成分区：每区覆盖 ≥ ``zone_need`` 才算 visited，达到
       ``passes_need`` 遍才算 passed；``passed/valid ≥ zone_pass_ratio``
       且最差区 ≥ ``hard_min`` 才判 OK，并给出缺区清单。

    保留 ``update(...)->coverage`` / ``done`` / ``heat_overlay`` 旧接口。
    """

    def __init__(self, roi: RoiConfig, cells: int = 40, learn_rate: float = 0.02,
                 history: int = 200, var_threshold: int = 64, dilate: int = 7,
                 cell_hot: float = 0.25, confirm: int = 15, cover_need: float = 0.85,
                 global_limit: float = 0.40,
                 mode: str = "framediff", diff_thr: int = 30,
                 min_area: int = 300, max_area: int = 80000,
                 tip_gate: int = 150, radius_px: int = 70,
                 heat_min: int = 1, decay: int = 0, settle_s: float = 0.5,
                 prefer_tool: int = 1, tool_h: tuple = (20, 45),
                 tool_s: int = 70, tool_v: int = 80,
                 tip_band: float = 0.08, down_scale: int = 4,
                 glove_rb: int = 15, glove_s_max: int = 110, glove_v_min: int = 120,
                 glove_min_area: int = 200, tool_gate: int = 180,
                 motion_min: float = 0.002,
                 # ---- v3：分区 / 扫掠 / 接触 ----
                 zone_mode: int = 1, zone_rows: int = 3, zone_cols: int = 8,
                 zone_need: float = 0.75, zone_pass_ratio: float = 0.0,
                 hard_min: float = 0.30, passes_need: int = 1, pass_hits: int = 0,
                 capsule_w_px: int = 0, contact_motion_min: float = 0.008,
                 min_step_px: float = 6.0, max_speed_px_s: float = 2200.0,
                 dwell_cap_s: float = 0.6, tip_conf_min: float = 0.35,
                 clean_margin_px: int = 2, confirm_s: float = 1.0,
                 overlay_period_s: float = 0.1, tip_dx: int = 0, tip_dy: int = 0,
                 allow_hand_fallback: int = 0, paint_gap_s: float = 0.35,
                 clean_y_max: float = 1.0, nozzle_stride: int = 2,
                 # ---- v4：焊环框探针模式（默认） ----
                 probe_mode: str = "rings",
                 ring_rel_gain: float = 0.75, ring_dark_delta: float = 0.30,
                 ring_diff_frac: float = 0.30, ring_diff_thr: int = 25,
                 ring_confirm: int = 3, ring_base_frames: int = 12,
                 ring_base_stride: int = 5, ring_margin: int = 2,
                 # ---- v6：吸尘器锁定 / 接触门控 ----
                 tool_mode: str = "off", tool_stride: int = 2,
                 head_stride: int = 2, head_conf_min: float = 0.85,
                 head_gate_frames: int = 2, head_gate_hold_s: float = 0.3,
                 head_gate_use_rows: int = 1, head_gate_row_pad: int = 1,
                 tool_conf_min: float = 0.35, tool_lock_frames: int = 3,
                 tool_gap_s: float = 0.5, tool_need_s: float = 1.0,
                 ring_tool_pad_px: int = 110, ring_base_motion: float = 0.05,
                 ring_base_min: int = 3, max_new_per_frame: int = 4,
                 ring_row_gate: int = 1, ring_row_need: float = 0.85,
                 ring_row_stall_s: float = 3.0,
                 tool_band_h: tuple = (18, 40), tool_band_s: int = 110,
                 tool_band_v: int = 110, tool_grey_s: int = 40,
                 tool_grey_v: tuple = (90, 210), tool_hand_px: int = 180,
                 tool_tip_len: int = 55,
                 # ---- v6：吸尘器运行音频门控（文件源可用） ----
                 audio_mode: int = 1, audio_tone_hz: float = 697.0,
                 audio_spike_ratio: float = 1000.0,
                 audio_on_ratio: float = 6.0,
                 audio_need_s: float = 1.0, audio_hold_s: float = 0.2,
                 mono: bool = False) -> None:
        self.roi = roi
        self.mono = bool(mono)
        self.cover_need = float(cover_need)
        self.mode = str(mode or "framediff")
        self.diff_thr = int(diff_thr)
        self.min_area = int(min_area)
        self.max_area = int(max_area)
        self.tip_gate = int(tip_gate)
        self.radius_px = int(radius_px)
        self.heat_min = max(1, int(heat_min))
        self.decay = max(0, int(decay))
        self.settle_s = float(settle_s)
        self.prefer_tool = int(prefer_tool)
        self.tool_h = (int(tool_h[0]), int(tool_h[1]))
        self.tool_s = int(tool_s)
        self.tool_v = int(tool_v)
        self.tip_band = float(tip_band)
        self.glove_rb = int(glove_rb)
        self.glove_s_max = int(glove_s_max)
        self.glove_v_min = int(glove_v_min)
        self.glove_min_area = int(glove_min_area)
        self.tool_gate = int(tool_gate)
        self.motion_min = float(motion_min)
        self.dilate = int(dilate)
        self.global_limit = float(global_limit)

        # 旧 MOG2 参数（mode="mog2" 时使用）
        self.cells = int(cells)
        self.cell_hot = float(cell_hot)
        self.confirm = int(confirm)
        self.learn_rate = float(learn_rate)
        self._history_n = int(history)
        self._var_threshold = int(var_threshold)
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=self._history_n, varThreshold=self._var_threshold,
            detectShadows=False)

        # ---- v3 参数
        self.zone_mode = 1 if int(zone_mode) else 0
        self.zone_rows = max(1, int(zone_rows))
        self.zone_cols = max(1, int(zone_cols))
        self.zone_need = float(np.clip(zone_need, 0.05, 1.0))
        self.zone_pass_ratio = (float(zone_pass_ratio) if float(zone_pass_ratio) > 0
                                else float(cover_need))
        self.hard_min = float(np.clip(hard_min, 0.0, 1.0))
        self.passes_need = max(1, int(passes_need))
        self.pass_hits = max(1, int(pass_hits or heat_min))
        self.capsule_w_px = int(capsule_w_px or max(20, 2 * self.radius_px))
        self.contact_motion_min = float(contact_motion_min)
        self.min_step_px = float(min_step_px)
        self.max_speed_px_s = float(max_speed_px_s)
        self.dwell_cap_s = float(dwell_cap_s)
        self.tip_conf_min = float(tip_conf_min)
        self.clean_margin_px = int(clean_margin_px)
        self.confirm_s = float(confirm_s)
        self.overlay_period_s = float(overlay_period_s)
        self.tip_dx = int(tip_dx)
        self.tip_dy = int(tip_dy)
        self.paint_gap_s = float(paint_gap_s)
        self.clean_y_max = float(np.clip(clean_y_max, 0.3, 1.0))
        self.nozzle_stride = max(1, int(nozzle_stride))

        from .targets import NozzleTarget
        self.nozzle = NozzleTarget({
            "glove_rb": self.glove_rb, "glove_s_max": self.glove_s_max,
            "glove_v_min": self.glove_v_min, "glove_min_area": self.glove_min_area,
            "h_lo": self.tool_h[0], "h_hi": self.tool_h[1],
            "s_min": self.tool_s, "tool_v": self.tool_v,
            "tool_gate": self.tool_gate, "tip_band": self.tip_band,
            "prefer_tool": 0 if self.mono else self.prefer_tool,
            "allow_hand": 1 if self.mono else int(allow_hand_fallback),
            "mono": int(self.mono),
        })
        if self.mono:
            self.nozzle.set_work_area(roi.board_quad)

        self.down_scale = max(1, int(down_scale))
        rw, rh = roi.rect_size
        self.rw, self.rh = int(rw), int(rh)
        self.hm_w, self.hm_h = max(1, rw // self.down_scale), max(1, rh // self.down_scale)
        self.heat = np.zeros((self.hm_h, self.hm_w), np.uint16)
        self.count = self.heat          # 兼容旧调用 count[:] = 0
        self.coverage = 0.0
        self.last_fg_ratio = 0.0
        self.last_contact_motion = 0.0
        self.tip: tuple | None = None
        self.prev_tip: tuple | None = None
        self.prev_gray: np.ndarray | None = None
        self._active_since: float | None = None
        self._was_active = False
        self._prev_paint: tuple | None = None
        self._last_paint_t = -1e9
        self._dwell = 0.0
        self._last_t: float | None = None
        self._t = 0.0
        self._version = 0
        self._overlay_cache = None
        self._overlay_t = -1e9
        self._overlay_size = (0, 0)
        self._tip_conf = 0.0
        self._tip_source = "none"
        self._tip_width = 0.0
        self._nozzle_tick = 0
        self._nozzle_updated = False
        # ---- 标记定位（ArUco/AprilTag）：由 pipeline 每帧注入 ----
        # off=不参与；shadow=只 HUD/记录；gate=参与 near_tool 空间门控；
        # primary=尖端唯一来源（电批/未来工步）。
        self.marker_role = "off"
        self.marker_conf_min = 0.35
        self._marker_tip_rect: tuple | None = None
        self._marker_axis: tuple | None = None
        self._marker_ok = False
        self._marker_state = ""
        self._marker_rms = 0.0
        self._marker_ids: list = []
        self._marker_holding = False
        self._marker_reason = ""

        self._build_surface()
        self._build_zones()

        # ---- v4：焊环框探针模式（默认）
        # 不再定位吸头；把 52 个焊环框当作探针，吸尘器/工具压过哪个框就记哪个区域。
        self.probe_mode = str(probe_mode or "rings").strip().lower()
        self.ring_mode = 1 if self.probe_mode == "rings" else 0
        self.ring_rel_gain = float(ring_rel_gain)
        self.ring_dark_delta = float(ring_dark_delta)
        self.ring_diff_frac = float(ring_diff_frac)
        self.ring_diff_thr = int(ring_diff_thr)
        self.ring_confirm = max(1, int(ring_confirm))
        self.ring_base_frames = max(3, int(ring_base_frames))
        self.ring_base_stride = max(1, int(ring_base_stride))
        self._frame_no = 0
        if self.ring_mode:
            self._build_rings(int(ring_margin))

        # ---- v6：吸尘器锁定（参考视图）+ 接触代理门控
        self.tool_mode = str(tool_mode or "off").strip().lower()
        # 黑白模式没有黄胶带/灰管的颜色判据；工具锁定会永远锁不上，
        # 这里退回“焊环框探针 + 手势/运动”路径，避免整段吸尘卡死。
        if self.mono and self.tool_mode not in ("", "0", "off", "none"):
            self.tool_mode = "off"
        self.tool_stride = max(1, int(tool_stride))
        self.tool_conf_min = float(tool_conf_min)
        self.tool_lock_frames = max(1, int(tool_lock_frames))
        self.tool_gap_s = float(tool_gap_s)
        self.tool_need_s = float(tool_need_s)
        self.ring_tool_pad_px = float(ring_tool_pad_px)
        self.ring_base_motion = float(ring_base_motion)
        self.ring_base_min = max(1, int(ring_base_min))
        self.max_new_per_frame = max(1, int(max_new_per_frame))
        self.ring_row_gate = 1 if int(ring_row_gate) else 0
        self.ring_row_need = float(np.clip(ring_row_need, 0.0, 1.0))
        self.ring_row_stall_s = float(ring_row_stall_s)
        self.tool = None
        self._tool_tick = 0
        self._tool_locked = False
        self._tool_in_board = False
        self._tool_conf = 0.0
        self._tool_tip = None
        self._tool_tip_rect = None
        self._tool_seen_s = 0.0
        self._board_ref = None
        self._tool_board_scale = -1.0
        self._base_tick = 0
        # ---- 吸尘头强定位：shadow 只观察；head_gate 作为软位置门控
        self.head_mode = self.tool_mode in ("head", "head_shadow", "head_gate")
        self.head = None
        self.head_result = None
        self.head_tip_rect = None
        self.head_conf = 0.0
        self.head_stage = ""
        self.head_stride = max(1, int(head_stride))
        self.head_conf_min = float(np.clip(head_conf_min, 0.0, 1.0))
        self.head_gate_frames = max(1, int(head_gate_frames))
        self.head_gate_hold_s = max(0.0, float(head_gate_hold_s))
        self.head_gate_use_rows = 1 if int(head_gate_use_rows) else 0
        self.head_gate_row_pad = max(0, int(head_gate_row_pad))
        self._head_gate_hits = 0
        self._head_gate_last_t = -1e9
        self._head_gate_tip = None
        self.last_count_ok = True
        self.last_head_present = False
        self._head_tick = 0
        self._head_scale = -1.0
        if self.ring_mode and self.tool_mode == "hose":
            from .targets import HoseTarget
            self.tool = HoseTarget({
                "hand_gate_px": int(tool_hand_px),
                "lock_frames": self.tool_lock_frames,
                "unlock_s": self.tool_gap_s,
            })
        elif (self.ring_mode and
              self.tool_mode not in ("", "0", "off", "none",
                                     "head", "head_shadow", "head_gate")):
            from .targets import VacuumTarget
            self.tool = VacuumTarget({
                "band_h": (float(tool_band_h[0]), float(tool_band_h[1])),
                "band_s_min": int(tool_band_s), "band_v_min": int(tool_band_v),
                "grey_s_max": int(tool_grey_s),
                "grey_v_lo": int(tool_grey_v[0]), "grey_v_hi": int(tool_grey_v[1]),
                "hand_gate_px": int(tool_hand_px), "tip_len": int(tool_tip_len),
                "lock_frames": self.tool_lock_frames, "unlock_s": self.tool_gap_s,
                "mono": int(self.mono),
            })

        # ---- v6：音频“吸尘器运行”门控（文件源自动注入；无音轨回退视觉）
        self.audio_mode = 1 if int(audio_mode) else 0
        self.audio_tone_hz = float(audio_tone_hz)
        self.audio_spike_ratio = float(audio_spike_ratio)
        self.audio_on_ratio = float(audio_on_ratio)
        self.audio_need_s = float(audio_need_s)
        self.audio_hold_s = float(audio_hold_s)
        self.audio_gate = None
        self._audio_on = False
        self._audio_seen_s = 0.0
        self._audio_last_t: float | None = None

    def set_audio_gate(self, gate) -> None:
        """注入音轨门控（None=不用音频，回退视觉）。"""
        self.audio_gate = gate if self.audio_mode else None
        self._audio_seen_s = 0.0
        self._audio_last_t = None

    def set_hand_target(self, hand) -> None:
        """黑白模式复用主流水线的 HandTarget，避免吸尘阶段重复检测。"""
        if self.mono and hand is not None:
            self.nozzle.set_hand_target(hand)

    def set_marker_role(self, role: str) -> None:
        """标记定位的参与方式：off / shadow / gate / primary。"""
        role = str(role or "off").strip().lower()
        self.marker_role = role if role in ("off", "shadow", "gate",
                                            "primary") else "off"

    def set_marker(self, tip_rect=None, conf: float = 0.0, state: str = "",
                   rms: float = 0.0, ids=None, axis=None,
                   holding: bool = False, reason: str = "") -> None:
        """注入本帧标记尖端（矫正图坐标）；None=本帧不可用。

        只做“工具在哪”的空间信息，不改变每环外观判据/完成阈值：
        - shadow：只写 self.tip（HUD/记录），不参与计数；
        - gate：覆盖 tip_rect（near_tool），不改变 count_ok 的音频语义；
        - primary：覆盖 tip_rect，并把标记当作“工具在场”的证据。
        """
        self._marker_tip_rect = (tuple(tip_rect)
                                 if tip_rect is not None else None)
        self._marker_axis = tuple(axis) if axis is not None else None
        self._marker_state = str(state or "")
        self._marker_rms = float(rms or 0.0)
        self._marker_ids = list(ids or [])
        self._marker_holding = bool(holding)
        self._marker_ok = bool(
            self._marker_tip_rect is not None
            and self.marker_role in ("shadow", "gate", "primary")
            and self._marker_state in ("ok", "tracking", "hold")
            and float(conf or 0.0) >= self.marker_conf_min)
        self._marker_reason = str(reason or "")

    def _marker_usable(self, role: str) -> bool:
        """本帧标记能否作为该角色的证据。"""
        return bool(self._marker_ok and self.marker_role == role)

    # ------------------------------------------------------------ 清扫面/分区
    def _build_surface(self) -> None:
        ds = self.down_scale
        self._clean_u8 = np.ones((self.hm_h, self.hm_w), np.uint8)
        surfaces = getattr(self.roi, "vacuum_surface", []) or []
        if surfaces:
            self._clean_u8[:] = 0
            for q in surfaces:
                try:
                    pts = self.roi.ref_quad_in_rect(q.quad) / ds
                except Exception:                     # noqa: BLE001
                    continue
                cv2.fillPoly(self._clean_u8, [np.int32(np.round(pts))], 1)
        for q in (getattr(self.roi, "vacuum_keepout", []) or []):
            try:
                pts = self.roi.ref_quad_in_rect(q.quad) / ds
            except Exception:                         # noqa: BLE001
                continue
            cv2.fillPoly(self._clean_u8, [np.int32(np.round(pts))], 0)
        m = max(0, int(round(self.clean_margin_px / ds)))
        if m > 0:
            self._clean_u8 = cv2.erode(
                self._clean_u8, np.ones((2 * m + 1, 2 * m + 1), np.uint8))
        if self.clean_y_max < 0.999:
            y_cut = max(1, int(round(self.hm_h * self.clean_y_max)))
            self._clean_u8[y_cut:, :] = 0
        self._clean = self._clean_u8.astype(bool)

    def _build_zones(self) -> None:
        rows, cols = self.zone_rows, self.zone_cols
        nz = rows * cols
        zid = np.zeros((self.hm_h, self.hm_w), np.int16)
        self._zone_rects: list[tuple] = []
        self._zone_labels: list[str] = []
        for r in range(rows):
            y0 = self.hm_h * r // rows
            y1 = self.hm_h * (r + 1) // rows
            for c in range(cols):
                x0 = self.hm_w * c // cols
                x1 = self.hm_w * (c + 1) // cols
                zid[y0:y1, x0:x1] = r * cols + c + 1
                self._zone_rects.append((x0, y0, x1, y1))
                self._zone_labels.append(f"R{r}C{c}")
        zid[~self._clean] = 0
        self._zone_id = zid
        self._zone_flat = zid.ravel()
        self._zone_counts = np.bincount(
            self._zone_flat, minlength=nz + 1)[1:].astype(np.float32)
        self._valid = self._zone_counts > 0
        self.zone_coverage = np.zeros(nz, np.float32)
        self.zone_passed = np.zeros(nz, bool)
        self.valid_count = int(self._valid.sum())
        self.passed_count = 0
        self.missed_zones: list[tuple] = []
        self.progress = 0.0
        self._done_state = False
        self._done_since: float | None = None
        self._paint = np.zeros((self.hm_h, self.hm_w), np.uint8)

    # ------------------------------------------------------ v4 焊环探针
    def _build_rings(self, margin: int) -> None:
        rw, rh = self.rw, self.rh
        self.ring_rects: list[tuple] = []
        for r in self.roi.rings:
            x, y, w, h = r.rect_in(self.roi.H_board)
            x -= margin
            y -= margin
            w += 2 * margin
            h += 2 * margin
            x, y = max(0, x), max(0, y)
            w, h = max(1, min(rw - x, w)), max(1, min(rh - y, h))
            self.ring_rects.append((int(x), int(y), int(w), int(h)))
        n = len(self.ring_rects)
        self.ring_labels = [r.name for r in self.roi.rings]
        self.ring_rows = int(getattr(self.roi, "ring_rows", 0)) or 1
        self._ring_row = [int(r.extra.get("row", 0)) for r in self.roi.rings]
        self._row_last_t = [-1e9] * self.ring_rows
        self._row_hot_since = [-1.0] * self.ring_rows
        self._ring_warm: list[deque] = [deque(maxlen=self.ring_base_frames)
                                        for _ in range(n)]
        self._ring_neutral_warm: list[deque] = [deque(maxlen=self.ring_base_frames)
                                                for _ in range(n)]
        self._global_warm: deque = deque(maxlen=self.ring_base_frames)
        self._ring_base: list[np.ndarray | None] = [None] * n
        self._ring_base_ok = np.zeros(n, bool)
        self._ring_neutral_base = np.zeros(n, np.float32)
        self._ring_prev_v: list[np.ndarray | None] = [None] * n
        self._ring_visited = np.zeros(n, bool)
        self._ring_visits = np.zeros(n, int)
        self._ring_occ = np.zeros(n, int)
        self._ring_last = [-1e9] * n
        self._ring_base_ready = False
        self._ring_g0 = 0.0
        self._ring_active_since: float | None = None
        self._ring_prev_gray: np.ndarray | None = None
        self.valid_count = n
        self.passed_count = 0
        self.coverage = 0.0
        self.progress = 0.0
        self.missed_zones = [(lab, 0.0) for lab in self.ring_labels]

    def _sample_rings(self, v: np.ndarray) -> None:
        for i, (x, y, w, h) in enumerate(self.ring_rects):
            self._ring_warm[i].append(v[y:y + h, x:x + w].copy())
        self._global_warm.append(float(np.percentile(v, 90)))

    @property
    def needs_ref(self) -> bool:
        """v6 锁定模式需要稳像参考视图（半分辨率）来定位吸尘器。

        音频只说明“电机在转”，不能说明吸嘴在哪个环；只要配置了视觉
        工具跟踪，就仍需要参考视图，二者是“电机 + 位置”同时成立。
        """
        return bool(self.ring_mode and
                    (self.tool is not None or self.head_mode))

    def _freeze_ring(self, i: int) -> None:
        """冻结第 i 个环的基线（逐环，互不等待）。"""
        if self._ring_base_ok[i] or not self._ring_warm[i]:
            return
        self._ring_base[i] = np.median(
            np.stack(list(self._ring_warm[i]), axis=0), axis=0).astype(np.uint8)
        if self._ring_neutral_warm[i]:
            self._ring_neutral_base[i] = float(
                np.median(self._ring_neutral_warm[i]))
        if self._ring_g0 <= 0.0 and self._global_warm:
            self._ring_g0 = float(np.median(self._global_warm))
        self._ring_base_ok[i] = True

    def _reset_ring_state(self) -> None:
        self._ring_visited[:] = False
        self._ring_visits[:] = 0
        self._ring_occ[:] = 0
        self._ring_last = [-1e9] * len(self.ring_labels)
        self._row_last_t = [-1e9] * max(1, int(self.ring_rows))
        self._row_hot_since = [-1.0] * max(1, int(self.ring_rows))
        self.coverage = 0.0
        self.progress = 0.0
        self.passed_count = 0
        self.valid_count = len(self.ring_labels)
        self.missed_zones = [(lab, 0.0) for lab in self.ring_labels]
        self._done_state = False
        self._done_since = None

    def _update_ring_stats(self, t: float) -> None:
        n = len(self.ring_rects)
        self.coverage = float(self._ring_visited.mean()) if n else 0.0
        self.progress = self.coverage
        self.passed_count = int(self._ring_visited.sum())
        self.valid_count = n
        self.missed_zones = [(self.ring_labels[i], 0.0)
                             for i in range(n) if not self._ring_visited[i]]
        if self.audio_gate is not None and self.audio_mode:
            need_seen = self.audio_need_s
            seen = self._audio_seen_s
        else:
            need_seen = 0.0
            seen = float("inf")
        if self.tool is not None:
            need_seen = max(need_seen, self.tool_need_s)
            seen = min(seen, self._tool_seen_s)
        if not (self.audio_gate is not None and self.audio_mode) and self.tool is None:
            need_seen = 0.0
            seen = 0.0
        cond = (self.coverage >= self.cover_need
                and seen >= need_seen)
        if cond:
            if self._done_since is None:
                self._done_since = t
            self._done_state = (t - self._done_since) >= self.confirm_s
        else:
            self._done_since = None
            self._done_state = False

    def _update_rings(self, rect_bgr: np.ndarray, t: float,
                      gray: np.ndarray | None, hsv: np.ndarray | None,
                      active: bool, ref_bgr: np.ndarray | None = None,
                      ref_hsv: np.ndarray | None = None,
                      ref_gray: np.ndarray | None = None,
                      ref_scale: float = 1.0) -> float:
        self._frame_no += 1
        self._t = t
        if hsv is None:
            hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
        s_all = hsv[:, :, 1]
        v_all = hsv[:, :, 2]
        if not active:
            return self.coverage
        if gray is None:
            gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)

        # ---- v6：音频门控优先（文件源），否则回退视觉锁定
        audio_active = bool(self.audio_gate is not None and self.audio_mode)
        if audio_active:
            self._audio_on = bool(self.audio_gate.is_on(t))
            if self._audio_on:
                if self._audio_last_t is not None:
                    self._audio_seen_s += float(
                        np.clip(t - self._audio_last_t, 0.0, 0.3))
                self._audio_last_t = t
        else:
            self._audio_on = False

        # ---- v6：吸尘器锁定（参考视图）+ 吸嘴尖映射到矫正图
        # 音频只做“电机在转”的开关；只要配了工具跟踪，就同时要求
        # 吸嘴在板内/锁定量足够，避免只靠声音把机身遮挡算成清扫。
        tool_on = self.tool is not None
        if tool_on and ref_bgr is not None:
            self._tool_tick += 1
            if self._tool_tick % self.tool_stride == 1:
                if abs(float(ref_scale) - self._tool_board_scale) > 1e-6:
                    self._tool_board_scale = float(ref_scale)
                    self._board_ref = (np.asarray(self.roi.board_quad, np.float32)
                                       * float(ref_scale))
                    self.tool.set_board(self._board_ref)
                self.tool.update(ref_bgr, ref_hsv, ref_gray, t)
            self._tool_locked = bool(self.tool.locked)
            self._tool_in_board = bool(self.tool.in_board)
            self._tool_conf = float(self.tool.conf)
            self._tool_tip = self.tool.tip
            self._tool_seen_s = float(self.tool.seen_in_board_s)
        elif not tool_on:
            self._tool_locked = self._tool_in_board = False
            self._tool_conf = 0.0
            self._tool_tip = None
            self._tool_seen_s = 0.0

        # ---- 吸尘头强定位（shadow）：只存 HUD/追溯，不参与 count_ok
        if self.head_mode and ref_bgr is not None:
            self._head_tick += 1
            if (self.head is None or
                    abs(float(ref_scale) - float(self._head_scale)) > 1e-6):
                try:
                    from .vacuum_head import VacuumHeadDetector
                    self.head = VacuumHeadDetector(input_scale=float(ref_scale))
                    self._head_scale = float(ref_scale)
                except Exception:
                    self.head = None
            if (self.head is not None and
                    (self._head_tick - 1) % self.head_stride == 0):
                board_ref = (np.asarray(self.roi.board_quad, np.float32) *
                             float(ref_scale))
                try:
                    self.head_result = self.head.detect(
                        ref_bgr, ref_hsv, ref_gray, t=t,
                        board_poly=board_ref, frame_idx=self._frame_no)
                except Exception as exc:            # noqa: BLE001
                    print(f"[head_shadow] {exc}")
                    self.head_result = None
            if self.head_result is not None:
                self.head_conf = float(self.head_result.conf)
                self.head_stage = (self.head_result.best.stage
                                   if self.head_result.best is not None else "")
                h_tip = self.head_result.tip
                if h_tip is not None and ref_scale > 0:
                    s = max(1e-6, float(ref_scale))
                    pts = np.asarray([[h_tip[0] / s, h_tip[1] / s]],
                                     np.float32).reshape(-1, 1, 2)
                    mapped = cv2.perspectiveTransform(
                        pts, self.roi.H_board).reshape(-1, 2)[0]
                    self.head_tip_rect = (float(mapped[0]) + self.tip_dx,
                                          float(mapped[1]) + self.tip_dy)
                else:
                    self.head_tip_rect = None
        elif not self.head_mode:
            self.head_result = None
            self.head_tip_rect = None
            self.head_conf = 0.0
            self.head_stage = ""

        head_in_board = False
        if (self.head_result is not None and
                self.head_result.tip is not None):
            try:
                poly = (np.asarray(self.roi.board_quad, np.float32)
                        .reshape(-1, 2) * float(ref_scale))
                head_in_board = cv2.pointPolygonTest(
                    poly, (float(self.head_result.tip[0]),
                           float(self.head_result.tip[1])), False) >= 0
            except Exception:
                head_in_board = bool(self.head_result.in_board)
        head_ok_now = bool(
            self.tool_mode == "head_gate"
            and self.head_result is not None
            and self.head_result.best is not None
            and str(self.head_stage) == "head"
            and head_in_board
            and self.head_tip_rect is not None
            and self.head_conf >= self.head_conf_min)
        if head_ok_now:
            self._head_gate_hits += 1
            self._head_gate_last_t = t
            self._head_gate_tip = self.head_tip_rect
        elif t - self._head_gate_last_t > self.head_gate_hold_s:
            self._head_gate_hits = 0
        head_present = bool(
            self.tool_mode == "head_gate"
            and self._head_gate_hits >= self.head_gate_frames
            and self._head_gate_tip is not None
            and t - self._head_gate_last_t <= self.head_gate_hold_s)
        # 音频门控存在但还没开（吸尘前）时不要用 head 门控影响基线采样；
        # 音频已开 / 无音频（实时）时才真正限制环。
        gate_active = bool(head_present and
                           (not audio_active or self._audio_on))
        self._tool_tip_rect = None
        if self._tool_tip is not None and ref_scale > 0:
            s = max(1e-6, float(ref_scale))
            pts = np.asarray([[self._tool_tip[0] / s,
                               self._tool_tip[1] / s]], np.float32).reshape(-1, 1, 2)
            mapped = cv2.perspectiveTransform(pts, self.roi.H_board).reshape(-1, 2)[0]
            self._tool_tip_rect = (float(mapped[0]) + self.tip_dx,
                                   float(mapped[1]) + self.tip_dy)
        # head_gate：head 尖端可信时用它限制环；否则回退旧工具/音频，不死锁
        self.tip = self._head_gate_tip if gate_active else self._tool_tip_rect
        # 标记定位：gate/primary 用作空间门控；shadow 只画 HUD（不参与计数）
        marker_ok = bool(self._marker_ok
                         and self.marker_role in ("gate", "primary"))
        marker_shadow = bool(self._marker_ok
                             and self.marker_role == "shadow")
        if marker_ok:
            self.tip = self._marker_tip_rect
            self._tip_source = "marker"
            self._tip_conf = 1.0
        elif marker_shadow and self.tip is None:
            self.tip = self._marker_tip_rect
            self._tip_source = "marker_shadow"
        tool_ok = (tool_on and self._tool_locked and self._tool_in_board
                   and self._tool_conf >= self.tool_conf_min
                   and self._tool_tip_rect is not None)
        if gate_active:
            tool_ok = True
        if marker_ok and self.marker_role == "primary":
            # primary（电批）：标记就是“工具在场”的证据；标记丢失时
            # marker_ok=False，自然回退原逻辑，不会把工序锁死。
            tool_ok = True
        audio_ok = self._audio_on if audio_active else True
        if (self.tool is not None or gate_active
                or (marker_ok and self.marker_role == "primary")):
            count_ok = audio_ok and tool_ok
        else:
            count_ok = audio_ok
        # 黑白模式没有黄胶带/灰管工具锁；如果也没有音频门控（实时相机），
        # 只剩“焊环框有运动”这一条弱证据，不能算吸尘，避免误放。
        if (self.mono and self.tool is None and not audio_active
                and not (marker_ok and self.marker_role == "primary")):
            count_ok = False
        self.last_count_ok = bool(count_ok)
        self.last_head_present = bool(gate_active)
        tip_rect = self._head_gate_tip if gate_active else self._tool_tip_rect
        if marker_ok:
            tip_rect = self._marker_tip_rect
        n = len(self.ring_rects)
        centers = [(x + w / 2.0, y + h / 2.0)
                   for x, y, w, h in self.ring_rects]
        head_row = None
        if (gate_active and self.head_gate_use_rows and self._ring_row
                and tip_rect is not None):
            best_i = min(
                range(len(centers)),
                key=lambda j: ((centers[j][0] - tip_rect[0]) ** 2 +
                               (centers[j][1] - tip_rect[1]) ** 2))
            head_row = int(self._ring_row[best_i])

        def near_tool(i: int) -> bool:
            # 没有可信工具位置时才退化为“音频在转就允许所有环”。
            if self.tool is None and not gate_active and not marker_ok:
                return bool(audio_active)
            if tip_rect is None:
                return False
            if head_row is not None:
                # 吸尘按排扫：只允许当前排 ±pad 的环，比圆形距离稳
                return abs(int(self._ring_row[i]) - head_row) \
                    <= self.head_gate_row_pad
            cx, cy = centers[i]
            return float(np.hypot(cx - tip_rect[0], cy - tip_rect[1])) \
                <= self.ring_tool_pad_px

        # ---- 逐环基线：被吸尘器压住的环不采样；稳定帧才入窗
        self._base_tick += 1
        sample_tick = (self._base_tick % self.ring_base_stride == 0)
        if sample_tick:
            self._global_warm.append(float(np.percentile(v_all, 90)))
        for i, (x, y, w, h) in enumerate(self.ring_rects):
            cur_v = v_all[y:y + h, x:x + w]
            prev = self._ring_prev_v[i]
            self._ring_prev_v[i] = cur_v.copy()
            if self._ring_base_ok[i]:
                continue
            if audio_active:
                if self._audio_on:
                    continue               # 吸尘器运行中不再更新基线
            elif tool_ok and near_tool(i):
                continue
            if not sample_tick:
                continue
            if prev is not None and prev.shape == cur_v.shape:
                mot = float((cv2.absdiff(cur_v, prev) > 12).mean())
                if mot > self.ring_base_motion:
                    continue
            self._ring_warm[i].append(cur_v.copy())
            neutral = ((s_all[y:y + h, x:x + w] <= 45) &
                       (cur_v >= 90) & (cur_v <= 205))
            self._ring_neutral_warm[i].append(float(neutral.mean()))
            if len(self._ring_warm[i]) >= self.ring_base_frames:
                if count_ok:
                    self._freeze_ring(i)
            elif count_ok and len(self._ring_warm[i]) >= self.ring_base_min:
                self._freeze_ring(i)
        self._ring_base_ready = bool(self._ring_base_ok.all()) if n else False

        # 吸尘器未运行 / 未锁定：不计数
        if not count_ok:
            self._ring_occ[:] = 0
            self._update_ring_stats(t)
            return self.coverage

        # 首次接触/首次运行：把已有 >=ring_base_min 样本的环一起冻结
        for i in range(n):
            if (not self._ring_base_ok[i]
                    and len(self._ring_warm[i]) >= self.ring_base_min):
                self._freeze_ring(i)

        g = float(np.percentile(v_all, 90)) / max(1.0, self._ring_g0)
        g = float(np.clip(g, 0.6, 1.6))
        hot: list[int] = []
        for i, (x, y, w, h) in enumerate(self.ring_rects):
            b = self._ring_base[i]
            if not self._ring_base_ok[i] or b is None:
                continue
            if not near_tool(i):
                self._ring_occ[i] = 0
                continue
            cur = v_all[y:y + h, x:x + w]
            if b.shape != cur.shape:
                continue
            bm = float(np.median(b))
            cm = float(np.median(cur))
            rel = (cm / max(1.0, bm)) / max(1e-3, g)
            vn = cur.astype(np.float32) / max(1e-3, g)
            diff = float((np.abs(vn - b.astype(np.float32))
                          > self.ring_diff_thr).mean())
            dark = (float((vn < 0.7 * bm).mean())
                    - float((b < 0.7 * bm).mean()))
            occ_old = (rel < self.ring_rel_gain
                       or diff > self.ring_diff_frac
                       or dark > self.ring_dark_delta)
            # 注意：不再把“中性灰管身有厚度”当成正证据。机身/软管压过
            # 环也会形成灰暗厚度，和吸嘴接触无法区分；机体只由吸嘴尖
            # 邻域 + 环局部变化决定，不能再额外加分。
            if occ_old:
                self._ring_occ[i] += 1
            else:
                self._ring_occ[i] = max(0, self._ring_occ[i] - 1)
            if (self._ring_occ[i] >= self.ring_confirm
                    and not self._ring_visited[i]):
                hot.append(i)
        # 行序门控：吸尘器从上排往下排扫，下一排必须等上一排走完大半；
        # 上排久无进展时按 row_stall_s 放行，避免卡死。
        if self.ring_row_gate and hot:
            nrows = max(1, self.ring_rows)
            counts = [0] * nrows
            vis = [0] * nrows
            for j, rr in enumerate(self._ring_row):
                if 0 <= rr < nrows:
                    counts[rr] += 1
                    if self._ring_visited[j]:
                        vis[rr] += 1
            ratios = [vis[k] / max(1, counts[k]) for k in range(nrows)]
            allowed = []
            for i in hot:
                rr = self._ring_row[i] if i < len(self._ring_row) else 0
                if rr <= 0:
                    allowed.append(i)
                    continue
                prev = rr - 1
                if (ratios[prev] >= self.ring_row_need
                        or (self._row_last_t[prev] > -1e8
                            and t - self._row_last_t[prev]
                            >= self.ring_row_stall_s)):
                    allowed.append(i)
                    self._row_hot_since[rr] = -1.0
                else:
                    if self._row_hot_since[rr] < 0:
                        self._row_hot_since[rr] = t
                    if (t - self._row_hot_since[rr]
                            >= self.ring_row_stall_s):
                        allowed.append(i)
                        self._row_hot_since[rr] = -1.0
                    else:
                        self._ring_occ[i] = 0
            hot = allowed
        # 全局事件保护：同一帧点亮过多环，必然是光照/手臂整体变化
        if len(hot) > self.max_new_per_frame:
            for i in hot:
                self._ring_occ[i] = 0
            hot = []
        for i in hot:
            self._ring_visited[i] = True
            self._ring_visits[i] += 1
            self._ring_last[i] = t
            rr = self._ring_row[i] if i < len(self._ring_row) else 0
            if 0 <= rr < len(self._row_last_t):
                self._row_last_t[rr] = t

        self._update_ring_stats(t)
        return self.coverage

    @property
    def ring_row_counts(self) -> list[int]:
        rows = max(1, self.ring_rows)
        out = [0] * rows
        for i, r in enumerate(self.roi.rings):
            if not self._ring_visited[i]:
                continue
            row = int(r.extra.get("row", 0))
            if 0 <= row < rows:
                out[row] += 1
        return out

    # ------------------------------------------------------ 多视角 item 视图
    def ring_items(self) -> list[dict]:
        """吸尘环级 item：供多视角 items_any/items_all 按 R#C# 合并。"""
        confirm = max(1, int(getattr(self, "ring_confirm", 1) or 1))
        out: list[dict] = []
        for i, label in enumerate(self.ring_labels):
            done = bool(self._ring_visited[i])
            visits = int(self._ring_visits[i]) if i < len(self._ring_visits) else 0
            progress = 1.0 if done else min(0.99, visits / confirm)
            out.append({
                "label": str(label), "done": done, "progress": float(progress),
                "state": "visited" if done else "idle",
            })
        return out

    def zone_items(self) -> list[dict]:
        """吸尘分区 item（zone 模式）：标签由 Z 前缀区分焊环命名空间。"""
        out: list[dict] = []
        for i, label in enumerate(self._zone_labels):
            done = bool(self.zone_passed[i])
            out.append({
                "label": str(label), "done": done,
                "progress": float(self.zone_coverage[i]),
                "state": "passed" if done else "ing",
            })
        return out

    def _ring_overlay(self, size: tuple[int, int]) -> np.ndarray:
        rw, rh = int(size[0]), int(size[1])
        color = np.zeros((rh, rw, 3), np.uint8)
        alpha = np.zeros((rh, rw), np.uint8)
        for i, ring in enumerate(self.roi.rings):
            pts = np.int32(np.round(self.roi.ref_quad_in_rect(ring.quad)))
            if self._ring_visited[i]:
                col, a, edge = (90, 220, 90), 70, (140, 255, 140)
            else:
                col, a, edge = (60, 60, 255), 45, (90, 90, 255)
            cv2.fillPoly(color, [pts], col)
            cv2.polylines(color, [pts], True, edge, 1)
            cv2.fillPoly(alpha, [pts], a)
            cv2.polylines(alpha, [pts], True, 200, 1)
        return np.dstack([color, alpha])

    # ------------------------------------------------------------ 状态
    def reset_counts(self) -> None:
        """只清完成证据，保留帧差参考帧/背景（解锁/补做时用）。"""
        self.heat.fill(0)
        self.coverage = 0.0
        self.progress = 0.0
        self.last_fg_ratio = 0.0
        self.last_contact_motion = 0.0
        self.tip = None
        self.prev_tip = None
        self.prev_gray = None
        self._marker_tip_rect = None
        self._marker_axis = None
        self._marker_ok = False
        self._marker_state = ""
        self._marker_holding = False
        self._active_since = None
        self._was_active = False
        self._prev_paint = None
        self._last_paint_t = -1e9
        self._dwell = 0.0
        self._tip_conf = 0.0
        self._tip_source = "none"
        self._tip_width = 0.0
        self._nozzle_tick = 0
        self._nozzle_updated = False
        self.zone_coverage[:] = 0
        self.zone_passed[:] = False
        self.passed_count = 0
        self.missed_zones = []
        self._done_state = False
        self._done_since = None
        self._version += 1
        self.nozzle.reset()
        if self.head is not None:
            self.head.reset()
        self.head_result = None
        self.head_tip_rect = None
        self.head_conf = 0.0
        self.head_stage = ""
        self.last_count_ok = True
        self.last_head_present = False
        self._head_gate_hits = 0
        self._head_gate_last_t = -1e9
        self._head_gate_tip = None
        self._head_tick = 0
        if self.ring_mode:
            self._reset_ring_state()
            for d in self._ring_warm:
                d.clear()
            for d in self._ring_neutral_warm:
                d.clear()
            self._global_warm.clear()
            self._ring_base = [None] * len(self._ring_base)
            self._ring_base_ok[:] = False
            self._ring_neutral_base[:] = 0.0
            self._ring_prev_v = [None] * len(self._ring_prev_v)
            self._ring_base_ready = False
            self._ring_active_since = None
            self._ring_prev_gray = None
            self._base_tick = 0
            self._tool_tick = 0
            self._tool_locked = False
            self._tool_in_board = False
            self._tool_conf = 0.0
            self._tool_tip = None
            self._tool_tip_rect = None
            self._tool_seen_s = 0.0
            self._audio_on = False
            self._audio_seen_s = 0.0
            self._audio_last_t = None
            if self.tool is not None:
                self.tool.reset()

    def reset(self) -> None:
        """完全重置（换产品/换轮次时用）。"""
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=self._history_n, varThreshold=self._var_threshold,
            detectShadows=False)
        if self.ring_mode:
            for d in self._ring_warm:
                d.clear()
            self._global_warm.clear()
            self._ring_base = [None] * len(self._ring_base)
            self._ring_base_ready = False
            self._ring_g0 = 0.0
        self.reset_counts()

    # ------------------------------------------------------------ 前景
    def _fg_framediff(self, gray: np.ndarray) -> np.ndarray:
        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            return np.zeros_like(gray, dtype=np.uint8)
        diff = cv2.absdiff(gray, self.prev_gray)
        fg = (diff > self.diff_thr).astype(np.uint8) * 255
        if self.dilate > 1:
            fg = cv2.dilate(fg, np.ones((self.dilate, self.dilate), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        return fg

    def _fg_mog2(self, rect_bgr: np.ndarray) -> np.ndarray:
        fg = self.bg.apply(rect_bgr, learningRate=self.learn_rate)
        if self.dilate > 1:
            fg = cv2.dilate(fg, np.ones((self.dilate, self.dilate), np.uint8))
        return fg

    # ------------------------------------------------------------ 统计/判定
    def _refresh_stats(self) -> None:
        nz = len(self._zone_labels)
        if nz == 0:
            self.coverage = 0.0
            self.progress = 0.0
            return
        covered = (self.heat >= self.pass_hits)
        sums = np.bincount(self._zone_flat, weights=covered.ravel(),
                           minlength=nz + 1)[1:]
        denom = np.maximum(1.0, self._zone_counts)
        self.zone_coverage = (sums / denom).astype(np.float32)
        reached = (self.heat >= self.pass_hits * self.passes_need)
        psums = np.bincount(self._zone_flat, weights=reached.ravel(),
                            minlength=nz + 1)[1:]
        self.zone_passed = (psums / denom) >= self.zone_need
        self.zone_passed &= self._valid
        if self._clean.any():
            self.coverage = float(covered[self._clean].mean())
        else:
            self.coverage = 0.0
        valid = self._valid
        self.valid_count = int(valid.sum())
        self.passed_count = int(self.zone_passed[valid].sum()) if self.valid_count else 0
        # 进度条按面积覆盖率走（连续、直观）；是否 OK 由分区规则决定
        self.progress = self.coverage
        missed = [(self._zone_labels[i], float(self.zone_coverage[i]))
                  for i in np.nonzero(valid & ~self.zone_passed)[0]]
        missed.sort(key=lambda item: item[1])
        self.missed_zones = missed

    def _update_done(self, t: float) -> None:
        if not self.zone_mode:
            self._done_state = self.coverage >= self.cover_need
            self._done_since = None
            return
        if self.valid_count == 0:
            cond = False
        else:
            min_cov = float(self.zone_coverage[self._valid].min())
            cond = (self.passed_count / self.valid_count >= self.zone_pass_ratio
                    and min_cov >= self.hard_min)
        if cond:
            if self._done_since is None:
                self._done_since = t
            self._done_state = (t - self._done_since) >= self.confirm_s
        else:
            self._done_since = None
            self._done_state = False

    @property
    def done(self) -> bool:
        return bool(self._done_state)

    # ------------------------------------------------------------ 更新
    def update(self, rect_bgr: np.ndarray, t: float = 0.0,
               gray: np.ndarray | None = None, hsv: np.ndarray | None = None,
               active: bool = True, ref_bgr: np.ndarray | None = None,
               ref_hsv: np.ndarray | None = None, ref_gray: np.ndarray | None = None,
               ref_scale: float = 1.0) -> float:
        if self.ring_mode:
            return self._update_rings(rect_bgr, t, gray, hsv, active,
                                      ref_bgr=ref_bgr, ref_hsv=ref_hsv,
                                      ref_gray=ref_gray, ref_scale=ref_scale)
        if gray is None:
            gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
        if hsv is None:
            hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
        dt = 1.0 / 30.0
        if self._last_t is not None:
            dt = float(np.clip(t - self._last_t, 1e-3, 0.2))
        self._last_t = t
        self._t = t

        if self.mode == "mog2":
            fg = self._fg_mog2(rect_bgr)
            self.prev_gray = gray.copy()
        else:
            fg = self._fg_framediff(gray)
            self.prev_gray = gray.copy()
        self.last_fg_ratio = float((fg > 0).mean())

        if not active:
            if self._was_active:
                self._was_active = False
                self._active_since = None
                self._prev_paint = None
                self._last_paint_t = -1e9
                self._dwell = 0.0
                self.tip = None
                self.nozzle.reset()
            return self.coverage
        if not self._was_active:
            self._was_active = True
            self._active_since = t
            self._prev_paint = None
            self._last_paint_t = -1e9
            self._dwell = 0.0
            self.nozzle.reset()

        # ---- 吸嘴口定位：优先在稳像参考视图里做（立体物在矫正图会拉花）
        # 分级调度：每 nozzle_stride 帧更新一次，中间帧沿用上一次结果
        self._nozzle_tick += 1
        self._nozzle_updated = False
        if self._nozzle_tick % self.nozzle_stride == 1:
            if ref_bgr is not None:
                self.nozzle.update(ref_bgr, ref_hsv, ref_gray, t)
            else:
                self.nozzle.update(rect_bgr, hsv, gray, t)
            self._nozzle_updated = True
        st = self.nozzle.state
        if ref_bgr is not None:
            tip = None
            width = 0.0
            if st.tip is not None:
                s = max(1e-6, float(ref_scale))
                pts = np.asarray([[st.tip[0] / s, st.tip[1] / s],
                                  [(st.tip[0] + st.width) / s, st.tip[1] / s]],
                                 np.float32)
                mapped = cv2.perspectiveTransform(
                    pts.reshape(-1, 1, 2), self.roi.H_board).reshape(-1, 2)
                tip = (float(mapped[0, 0]) + self.tip_dx,
                       float(mapped[0, 1]) + self.tip_dy)
                width = float(np.linalg.norm(mapped[1] - mapped[0]))
        else:
            tip = None
            width = 0.0
            if st.tip is not None:
                tip = (float(st.tip[0]) + self.tip_dx,
                       float(st.tip[1]) + self.tip_dy)
                width = float(st.width)
        conf = float(st.conf)
        tip_source = st.source
        # 标记定位（旧热力图分支）：gate/primary 优先用标记尖端；
        # shadow 只画 HUD，不参与喷涂。
        if (self._marker_ok
                and self.marker_role in ("gate", "primary")):
            tip = self._marker_tip_rect
            conf = 1.0
            width = 0.0
            tip_source = "marker"
        self.tip = tip
        self._tip_conf = conf
        self._tip_source = tip_source
        self._tip_width = width

        if self.settle_s > 0 and (t - (self._active_since or t)) < self.settle_s:
            self._refresh_stats()
            self._update_done(t)
            return self.coverage
        if self.last_fg_ratio > self.global_limit:
            self._prev_paint = None
            if self.decay > 0:
                np.subtract(self.heat, self.decay, out=self.heat, casting="unsafe")
                np.maximum(self.heat, 0, out=self.heat)
            self._refresh_stats()
            self._update_done(t)
            return self.coverage
        if tip is None or conf < self.tip_conf_min:
            # 短暂丢失不立刻断笔：超过 paint_gap_s 才在下一笔重新起头
            self._refresh_stats()
            self._update_done(t)
            return self.coverage

        tx, ty = tip
        ds = self.down_scale
        cx, cy = int(round(tx / ds)), int(round(ty / ds))
        on_surface = (0 <= cx < self.hm_w and 0 <= cy < self.hm_h
                      and self._clean[cy, cx])
        if not on_surface:
            self._refresh_stats()
            self._update_done(t)
            return self.coverage

        # ---- 接触证据：吸嘴周围一小块必须有帧差运动
        win = max(30, min(140, int(self.capsule_w_px)))
        x0 = max(0, int(tx - win / 2.0))
        y0 = max(0, int(ty - win / 2.0))
        x1 = min(self.rw, x0 + win)
        y1 = min(self.rh, y0 + win)
        local = float((fg[y0:y1, x0:x1] > 0).mean()) if x1 > x0 and y1 > y0 else 0.0
        self.last_contact_motion = local
        if local < self.contact_motion_min:
            self._refresh_stats()
            self._update_done(t)
            return self.coverage

        # 中间帧（吸头未更新）不落笔：上一帧的扫掠带已经覆盖这段路径，
        # 再画圆点只会得到“一点一点”的热力图。
        if not self._nozzle_updated:
            self._refresh_stats()
            self._update_done(t)
            return self.coverage

        # ---- 扫掠胶囊
        w_cells = max(2, int(round((width or self.capsule_w_px) / ds)))
        r_cells = max(1, w_cells // 2)
        self._paint.fill(0)
        painted = False
        new_stroke = (self._prev_paint is None or
                      (t - self._last_paint_t) > self.paint_gap_s)
        if new_stroke:
            cv2.circle(self._paint, (cx, cy), r_cells, 1, -1)
            self._dwell = 0.0
            painted = True
        else:
            px, py = self._prev_paint
            d = float(np.hypot(tx - px, ty - py))
            # 距离要按“上次落笔到现在”的实际时间算；隔帧更新时 dt 只有半程
            elapsed = max(1e-3, t - self._last_paint_t)
            speed = d / elapsed
            if speed > self.max_speed_px_s:
                cv2.circle(self._paint, (cx, cy), r_cells, 1, -1)
                self._dwell = 0.0
                painted = True
            elif d < self.min_step_px:
                self._dwell += dt
                if self._dwell <= self.dwell_cap_s:
                    cv2.circle(self._paint, (cx, cy), r_cells, 1, -1)
                    painted = True
            else:
                p0 = (int(round(px / ds)), int(round(py / ds)))
                cv2.line(self._paint, p0, (cx, cy), 1, w_cells, cv2.LINE_8)
                cv2.circle(self._paint, p0, r_cells, 1, -1)
                cv2.circle(self._paint, (cx, cy), r_cells, 1, -1)
                self._dwell = 0.0
                painted = True

        if painted:
            np.multiply(self._paint, self._clean_u8, out=self._paint)
            np.add(self.heat, self._paint, out=self.heat, casting="unsafe")
            np.minimum(self.heat, 255, out=self.heat)
            self._version += 1
            self.prev_tip = (tx, ty)
            self._prev_paint = (tx, ty)
            self._last_paint_t = t
        if self.decay > 0:
            np.subtract(self.heat, self.decay, out=self.heat, casting="unsafe")
            np.maximum(self.heat, 0, out=self.heat)
        self._refresh_stats()
        self._update_done(t)
        return self.coverage

    # ------------------------------------------------------------ 叠加层
    def heat_overlay(self, size: tuple[int, int], colormap: int = cv2.COLORMAP_JET,
                     _unused: float = 0.0, downscale: int = 2) -> np.ndarray:
        """热力图/焊环探针叠加（按 overlay_period_s 缓存）。"""
        size = (int(size[0]), int(size[1]))
        if (self._overlay_cache is not None and self._overlay_size == size
                and self._t - self._overlay_t < self.overlay_period_s):
            return self._overlay_cache
        if self.ring_mode:
            out = self._ring_overlay(size)
            self._overlay_cache = out
            self._overlay_t = self._t
            self._overlay_size = size
            return out
        scale = 255.0 / max(1.0, float(self.pass_hits) * 2.0)
        heat8 = np.clip(self.heat.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        heat8 = cv2.resize(heat8, size, interpolation=cv2.INTER_LINEAR)
        color = cv2.applyColorMap(heat8, colormap)
        alpha = np.clip(heat8.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
        mask = np.zeros((size[1], size[0]), np.uint8)

        sx = size[0] / max(1, self.hm_w)
        sy = size[1] / max(1, self.hm_h)
        for i, (x0, y0, x1, y1) in enumerate(self._zone_rects):
            if not self._valid[i]:
                continue
            cov = float(self.zone_coverage[i])
            if self.zone_passed[i]:
                col = (90, 220, 90)
            elif cov >= self.hard_min:
                col = (0, 200, 255)
            else:
                col = (60, 60, 255)
            a = (int(round(x0 * sx)), int(round(y0 * sy)))
            b = (int(round(x1 * sx)), int(round(y1 * sy)))
            cv2.rectangle(color, a, b, col, 1)
            cv2.rectangle(mask, a, b, 255, 1)
            if not self.zone_passed[i]:
                cv2.putText(color, f"{self._zone_labels[i]} {cov * 100:.0f}",
                            (a[0] + 4, a[1] + 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.36, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(mask, " ", (a[0] + 4, a[1] + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, 255, 1, cv2.LINE_AA)
        if self.tip is not None:
            p = (int(round(self.tip[0])), int(round(self.tip[1])))
            r = max(4, int(round((self._tip_width or self.capsule_w_px) / 2.0)))
            cv2.circle(color, p, r, (0, 255, 255), 2)
            cv2.drawMarker(color, p, (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
            cv2.circle(mask, p, r, 255, 2)
        alpha = np.maximum(alpha, (mask * 0.9).astype(np.uint8))
        out = np.dstack([color, alpha])
        self._overlay_cache = out
        self._overlay_t = self._t
        self._overlay_size = size
        return out


# --------------------------------------------------- 工序2b 长边关卡（塑料尺）
@dataclass
class EdgeCheckpointState:
    name: str
    progress: float = 0.0
    done: bool = False
    gates: int = 0
    passed: int = 0
    order_ok: bool = True


class EdgeCheckpointDetector:
    """沿长边等分若干关卡，要求手/工具依次通过（Studio ``checkpoint`` 的生产版）。

    对应工步：用塑料尺/手沿电池包长边整条刮拉、擦拭。
    与 ``EdgeSweepDetector`` 的区别：不看颜色/外观变化，而是看**目标位置**
    是否按顺序穿过每个关卡，因此对“尺子在长边上走完整条”更直接。

    ``source``：
    * ``hand``（默认）—— 用 ``HandTarget`` 在稳像参考视图里的位置；
    * ``motion`` —— 用矫正图 MOG2 前景，无需目标定位；
    * ``applicator`` —— 生产管线目前没有独立吸头目标，按 ``hand`` 处理。
    """

    def __init__(self, roi: RoiConfig, source: str = "hand", gates: int = 10,
                 axis: str = "auto", band: float = 0.7, perp_margin: int = 120,
                 require_order: int = 1, motion_hot: float = 0.15,
                 confirm: int = 2, needs: int = 0,
                 trim_start: float = 0.0, trim_end: float = 0.0,
                 history: int = 200, var_threshold: int = 64,
                 dilate: int = 3) -> None:
        self.roi = roi
        self.source = str(source or "hand")
        self.gates = max(2, int(gates))
        self.axis = str(axis or "auto")
        self.band = float(band)
        self.perp_margin = int(perp_margin)
        self.require_order = int(require_order)
        self.motion_hot = float(motion_hot)
        self.confirm = max(1, int(confirm))
        self.needs = max(0, int(needs))
        self.trim_start = max(0.0, min(0.4, float(trim_start)))
        self.trim_end = max(0.0, min(0.4, float(trim_end)))
        self.dilate = int(dilate)
        self._history_n = int(history)
        self._var_threshold = int(var_threshold)
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=self._history_n, varThreshold=self._var_threshold,
            detectShadows=False)
        self.edges = list(roi.long_edges)
        self._rects = [e.rect_in(roi.H_board) for e in self.edges]
        n = len(self.edges)
        self.states = [EdgeCheckpointState(e.name, gates=self.gates) for e in self.edges]
        self._hit = [np.zeros(self.gates, np.int32) for _ in range(n)]
        self._passed = [np.zeros(self.gates, bool) for _ in range(n)]
        self._order_ok = [True] * n
        self._val = [0.0] * n
        self._done = [False] * n

    # ------------------------------------------------------------ 状态
    def reset_counts(self) -> None:
        for i in range(len(self.edges)):
            self._hit[i][:] = 0
            self._passed[i][:] = False
            self._order_ok[i] = True
            self._val[i] = 0.0
            self._done[i] = False
            st = self.states[i]
            st.progress = 0.0
            st.done = False
            st.passed = 0
            st.order_ok = True
        if self.source == "motion":
            self._bg = cv2.createBackgroundSubtractorMOG2(
                history=self._history_n, varThreshold=self._var_threshold,
                detectShadows=False)

    def reset(self) -> None:
        self.reset_counts()

    # ------------------------------------------------------------ 几何
    def _layout(self, i: int, ref_scale: float):
        pts = np.asarray(self.edges[i].quad, dtype=np.float32) * float(ref_scale)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        if self.axis == "horizontal":
            horizontal = True
        elif self.axis == "vertical":
            horizontal = False
        else:
            horizontal = (x1 - x0) >= (y1 - y0)
        if horizontal:
            span = float(x1) - float(x0)
            if span > 1.0:
                x0 = float(x0) + span * self.trim_start
                x1 = float(x1) - span * self.trim_end
            if x1 <= x0:
                x1 = x0 + 1.0
            return float(x0), float(y0), float(x1), float(y1), True, \
                (float(x1) - float(x0)) / self.gates
        span = float(y1) - float(y0)
        if span > 1.0:
            y0 = float(y0) + span * self.trim_start
            y1 = float(y1) - span * self.trim_end
        if y1 <= y0:
            y1 = y0 + 1.0
        return float(x0), float(y0), float(x1), float(y1), False, \
            (float(y1) - float(y0)) / self.gates

    # ------------------------------------------------------------ 更新
    def update(self, rect_bgr: np.ndarray, hands=None, ref_scale: float = 0.5,
               gray: np.ndarray | None = None, active: bool = True) -> list:
        if not active:
            return self.states
        use_target = self.source in ("hand", "applicator")
        fg = None
        if not use_target:
            fg = self._bg.apply(rect_bgr, learningRate=0.02)
            if self.dilate > 1:
                fg = cv2.dilate(fg, np.ones((self.dilate, self.dilate), np.uint8))
        pts_all = list(hands or [])

        for i, edge in enumerate(self.edges):
            x0, y0, x1, y1, horizontal, w_size = self._layout(i, ref_scale)
            if w_size <= 0:
                continue
            hot = np.zeros(self.gates, bool)
            if use_target:
                perp = float(self.perp_margin)
                for pt in pts_all:
                    px, py = float(pt[0]), float(pt[1])
                    if horizontal:
                        axial, perp_d = px, py
                        a0, a1 = x0, x1
                        p_lo, p_hi = y0 - perp, y1 + perp
                    else:
                        axial, perp_d = py, px
                        a0, a1 = y0, y1
                        p_lo, p_hi = x0 - perp, x1 + perp
                    if not (a0 - 8 <= axial <= a1 + 8 and p_lo <= perp_d <= p_hi):
                        continue
                    frac = (axial - (x0 if horizontal else y0)) / max(1e-6, w_size)
                    if frac < 0 or frac >= self.gates:
                        continue
                    k = int(frac)
                    if abs((frac - k) - 0.5) <= self.band / 2.0:
                        hot[k] = True
            else:
                rect = self._rects[i]
                patch = _patch(fg if fg is not None else rect_bgr, rect, 2)
                if patch is None or patch.size == 0:
                    continue
                hmap = (patch > 60).astype(np.float32)
                axis_len = hmap.shape[1] if horizontal else hmap.shape[0]
                for k in range(self.gates):
                    a = int(k * axis_len / self.gates)
                    b = int((k + 1) * axis_len / self.gates)
                    seg = hmap[:, a:b] if horizontal else hmap[a:b, :]
                    if seg.size and float(seg.mean()) >= self.motion_hot:
                        hot[k] = True

            self._hit[i] = np.where(hot, self._hit[i] + 1,
                                    np.clip(self._hit[i] - 1, 0, None))
            self._passed[i] |= self._hit[i] >= self.confirm
            if self.require_order:
                idxs = np.where(self._passed[i])[0]
                self._order_ok[i] = bool(
                    len(idxs) <= 1 or (idxs[-1] - idxs[0] + 1 == len(idxs)))
            need = self.needs or self.gates
            got = int(self._passed[i].sum())
            self._val[i] = got / max(1, self.gates)
            self._done[i] = got >= need and (self._order_ok[i] or not self.require_order)
            st = self.states[i]
            st.progress = self._val[i]
            st.done = bool(self._done[i])
            st.passed = got
            st.order_ok = bool(self._order_ok[i])
        return self.states

    @property
    def done(self) -> bool:
        return bool(self.states) and all(s.done for s in self.states)

    @property
    def ratio(self) -> float:
        if not self.states:
            return 0.0
        return sum(s.progress for s in self.states) / len(self.states)

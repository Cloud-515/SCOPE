"""整幅画面运动跟踪：把 ROI 稳定地“钉”在工件上。

现场视频常由手持/云台拍摄，即使机位名义固定，长时段内也存在平移、轻微旋转、缩放
乃至透视变化。若直接使用硬编码像素坐标，几十秒后 ROI 就会明显跑偏。

本模块用“稀疏 LK 光流 + RANSAC”逐帧估计画面运动，累加到参考帧坐标系；周期性用 ORB
直接估计“当前帧←参考帧”以抑制累积漂移。默认使用单应矩阵（相机对平面场景的成像是
严格单应变换），也可退化为相似变换。全程只处理降采样灰度图，CPU 开销约 2~6 ms/帧。

坐标约定
--------
``matrix`` 为 2x3（相似）或 3x3（单应）变换，表示 **参考帧坐标 -> 当前帧坐标**，
坐标系是“检测倍率”下的图。对外接口使用原始像素坐标，内部自动换算。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

MODEL_SIMILARITY = "similarity"
MODEL_HOMOGRAPHY = "homography"


@dataclass
class TrackResult:
    """单帧跟踪结果。"""

    matrix: np.ndarray
    ok: bool
    inliers: int
    point_count: int = 0
    reanchored: bool = False

    @property
    def scale(self) -> float:
        M = self.matrix
        return float(np.hypot(M[0, 0], M[1, 0]))

    @property
    def angle_deg(self) -> float:
        M = self.matrix
        return float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))

    def describe(self) -> str:
        M = self.matrix
        return (f"{'OK ' if self.ok else 'LOST'} 内点{self.inliers:4d} 点{self.point_count:4d} "
                f"缩放{self.scale:.3f} 旋转{self.angle_deg:+.2f}° "
                f"平移({M[0, 2]:+.1f},{M[1, 2]:+.1f})"
                + ("  [重定位]" if self.reanchored else ""))


def _apply(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """把点集按变换 M（2x3 或 3x3）映射到目标坐标（pts: Nx2）。"""
    hom = np.hstack([pts.astype(np.float64), np.ones((pts.shape[0], 1))])
    if M.shape[0] == 2:
        return (hom @ M.T).astype(np.float32)
    proj = hom @ M.T
    return (proj[:, :2] / proj[:, 2:3]).astype(np.float32)


def _as3x3(M: np.ndarray) -> np.ndarray:
    return M if M.shape[0] == 3 else np.vstack([M, [0.0, 0.0, 1.0]])


def _compose(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """复合两个变换：返回 first ∘ second（先作用 second，再作用 first）。"""
    return (_as3x3(first) @ _as3x3(second))[: first.shape[0]]


def _warp(img: np.ndarray, M: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """按 2x3/3x3 变换重采样图像到指定尺寸。"""
    if M.shape[0] == 2:
        return cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _invert(M: np.ndarray) -> np.ndarray:
    """求 2x3（相似）或 3x3（单应）变换的逆。"""
    if M.shape[0] == 2:
        return cv2.invertAffineTransform(M)
    return np.linalg.inv(M)


def _sane_step(M: np.ndarray, M_prev: np.ndarray,
               max_translation: float = 150.0,
               max_scale_step: float = 1.25,
               max_angle_step: float = 6.0) -> bool:
    """判断从 ``M_prev`` 到 ``M`` 的单帧跳变是否合理（矩阵均为绝对变换）。

    逐帧运动很小，若估计出的相对变换出现大平移 / 大缩放 / 大旋转，说明本次估计被前景
    运动或误匹配带飞，应丢弃。
    """
    try:
        R = _compose(M, _invert(M_prev))
    except np.linalg.LinAlgError:
        return False
    if not np.all(np.isfinite(R)):
        return False
    tx, ty = float(R[0, 2]), float(R[1, 2])
    if (tx * tx + ty * ty) ** 0.5 > max_translation:
        return False
    sx = float(np.hypot(R[0, 0], R[1, 0]))
    if not (1.0 / max_scale_step < sx < max_scale_step):
        return False
    angle = abs(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))))
    if angle > max_angle_step:
        return False
    if abs(np.linalg.det(_as3x3(R))) < 1e-8:
        return False
    return True


class SceneTracker:
    """基于光流的画面运动跟踪器。

    参数
    ----
    ref_frame:
        参考帧（BGR，原始分辨率）。ROI 坐标均定义在该帧坐标系下。
    scale:
        跟踪与检测采用的降采样倍率（越小越快）。
    model:
        ``similarity``（4 自由度）或 ``homography``（8 自由度，默认，适合平面工件）。
    """

    def __init__(
        self,
        ref_frame: np.ndarray,
        scale: float = 0.5,
        model: str = MODEL_SIMILARITY,
        n_features: int = 260,
        min_inliers: int = 16,
        min_inlier_ratio: float = 0.30,
        win_size: int = 17,
        max_level: int = 3,
        detect_scale: float = 0.5,
        lost_patience: int = 3,
        ransac_threshold: float = 2.5,
        # 以下参数保留兼容旧调用，不参与主流程
        refresh_interval: int = 60,
        reanchor_interval: int = 60,
        use_static_mask: bool = False,
        mask_threshold: float = 60.0,
    ) -> None:
        self.scale = float(scale)
        self.model = model
        self.n_features = int(n_features)
        self.min_inliers = int(min_inliers)
        # 角点检测在跟踪图的再降采样上进行（仅用于提速，坐标会映射回来）
        self.detect_scale = float(detect_scale)
        # 参与 LK 的特征点少于该数量时，在预测视图上重新检测一批
        self.min_points = max(2 * self.min_inliers, int(self.n_features * 0.4))
        # 连续失败多少帧后启用 ORB 重定位
        self.lost_patience = int(lost_patience)
        self.ransac_threshold = float(ransac_threshold)
        # 兼容旧参数（已不参与主流程，仅保留以避免调用方改动）
        self.refresh_interval = int(refresh_interval)
        self.reanchor_interval = int(reanchor_interval)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.use_static_mask = bool(use_static_mask)
        self.mask_threshold = float(mask_threshold)

        self.ref_frame = ref_frame
        self.ref_size = (
            int(round(ref_frame.shape[1] * self.scale)),
            int(round(ref_frame.shape[0] * self.scale)),
        )
        self.ref_gray = self._prepare(ref_frame)

        self._orb = cv2.ORB_create(1200)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._ref_kp, self._ref_desc = self._orb.detectAndCompute(self.ref_gray, None)
        # 失锁重定位用更便宜的一路 ORB：再降采样 0.5，特征上限 600，
        # 避免跟踪丢失期间每帧 80~110ms 的 ORB 直接配准卡住检测循环。
        self._direct_scale = 0.5
        self._orb_direct = cv2.ORB_create(600)
        self._bf_direct = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._ref_direct_kp, self._ref_direct_desc = \
            self._compute_direct_ref()
        self._last_direct_t = -1e9
        self.reanchor_lost_interval_s = 0.15

        self._lk_params = dict(
            winSize=(win_size, win_size),
            maxLevel=max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        self.matrix: np.ndarray = (
            np.eye(2, 3, dtype=np.float64) if self.model == MODEL_SIMILARITY
            else np.eye(3, dtype=np.float64)
        )
        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self.frame_index = 0
        self.fail_streak = 0
        self.last_frame_ms = 0.0
        self.last_track_ms = 0.0
        self.breakdown: dict[str, float] = {}
        self.debug: dict[str, float] = {}

    # ------------------------------------------------------------------ 基础
    def _prepare(self, frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if abs(self.scale - 1.0) > 1e-6:
            gray = cv2.resize(gray, self.ref_size, interpolation=cv2.INTER_AREA)
        return gray

    def warmup(self) -> None:
        """预热首次调用的角点检测 / LK / RANSAC / ORB 直配，不改跟踪状态。

        冷启动后第一帧之后的 LK 与首轮 ORB 直配曾出现 70~300ms 的一次性
        抖动；在流水线构建完成时先空跑一遍代码路径，把这次开销移出实时循环。
        """
        try:
            base = self.ref_gray
            if base is None or base.size == 0:
                return
            pts = self._detect_points(base)
            if pts is not None and len(pts) >= self.min_inliers:
                shifted = np.ascontiguousarray(np.roll(base, 2, axis=1))
                try:
                    cv2.calcOpticalFlowPyrLK(
                        base, shifted, pts, None, **self._lk_params)
                except cv2.error:
                    pass
                try:
                    self._estimate_model(pts, pts + np.float32(2.0),
                                         self.ransac_threshold)
                except cv2.error:
                    pass
            self._estimate_direct(base)
        except Exception:                             # noqa: BLE001
            pass

    def _detect_points(self, gray: np.ndarray) -> np.ndarray | None:
        """在当前帧上检测角点（返回当前帧坐标）。

        检测在再降采样图上进行以省时，坐标会映射回跟踪分辨率。
        """
        if self.detect_scale < 1.0:
            small = cv2.resize(gray, None, fx=self.detect_scale, fy=self.detect_scale,
                               interpolation=cv2.INTER_AREA)
        else:
            small = gray
        pts = cv2.goodFeaturesToTrack(
            small, maxCorners=self.n_features, qualityLevel=0.01,
            minDistance=max(3, int(round(12 * self.detect_scale))), blockSize=5,
        )
        if pts is None:
            return None
        return (pts.reshape(-1, 2) / self.detect_scale).astype(np.float32)

    def _compute_direct_ref(self):
        s = float(self._direct_scale)
        ref_small = self.ref_gray
        if abs(s - 1.0) > 1e-6:
            ref_small = cv2.resize(self.ref_gray, None, fx=s, fy=s,
                                   interpolation=cv2.INTER_AREA)
        return self._orb_direct.detectAndCompute(ref_small, None)

    def reset(self, frame_bgr: np.ndarray | None = None) -> None:
        """把当前帧当作新的参考帧重新开始跟踪。"""
        if frame_bgr is not None:
            self.ref_frame = frame_bgr
            self.ref_gray = self._prepare(frame_bgr)
            self.ref_size = (self.ref_gray.shape[1], self.ref_gray.shape[0])
            self._ref_kp, self._ref_desc = self._orb.detectAndCompute(self.ref_gray, None)
            self._ref_direct_kp, self._ref_direct_desc = \
                self._compute_direct_ref()
        self.matrix = (
            np.eye(2, 3, dtype=np.float64) if self.model == MODEL_SIMILARITY
            else np.eye(3, dtype=np.float64)
        )
        self._prev_gray = None
        self._prev_pts = None
        self.frame_index = 0
        self.fail_streak = 0

    # ------------------------------------------------------------ 运动估计
    def _estimate_model(self, src: np.ndarray, dst: np.ndarray, threshold: float):
        """根据配置的模型估计变换，返回 (M, 内点数)。"""
        if self.model == MODEL_SIMILARITY:
            M, inl = cv2.estimateAffinePartial2D(
                src, dst, method=cv2.RANSAC,
                ransacReprojThreshold=threshold, maxIters=2000, confidence=0.995,
            )
            return M, (0 if inl is None else int(inl.sum()))
        M, inl = cv2.findHomography(
            src, dst, method=cv2.RANSAC,
            ransacReprojThreshold=threshold, maxIters=3000, confidence=0.995,
        )
        return M, (0 if inl is None else int(inl.sum()))

    def _estimate_direct(self, gray: np.ndarray):
        """用 ORB 直接估计 (当前 <- 参考帧)；内部在 0.5 倍图上配准再还原。

        跟踪丢失时它会被反复调用，全分辨率 ORB 检测+匹配 80~110ms/次会把
        检测循环拖垮；降采样后速度约为原来的 1/3~1/4，矩阵再映射回跟踪坐标。
        """
        if self._ref_direct_desc is None:
            return None, 0
        s = float(self._direct_scale)
        small = gray
        if abs(s - 1.0) > 1e-6:
            small = cv2.resize(gray, None, fx=s, fy=s,
                               interpolation=cv2.INTER_AREA)
        kp, desc = self._orb_direct.detectAndCompute(small, None)
        if desc is None or len(kp) < 12:
            return None, 0
        matches = self._bf_direct.match(self._ref_direct_desc, desc)
        if len(matches) < 10:
            return None, 0
        matches = sorted(matches, key=lambda m: m.distance)[:300]
        ref_pts = np.float32([self._ref_direct_kp[m.queryIdx].pt for m in matches])
        cur_pts = np.float32([kp[m.trainIdx].pt for m in matches])
        M, n_inl = self._estimate_model(ref_pts, cur_pts,
                                        max(2.0, 3.0 * s))
        eye = np.eye(2, 3) if M is not None and M.shape[0] == 2 else np.eye(3)
        if M is None or not _sane_step(M, eye):
            return None, 0
        if abs(s - 1.0) > 1e-6:
            sm = np.array([[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]])
            inv = np.array([[1.0 / s, 0.0, 0.0], [0.0, 1.0 / s, 0.0],
                            [0.0, 0.0, 1.0]])
            M = inv @ _as3x3(M) @ sm
            if self.model == MODEL_SIMILARITY:
                M = M[:2]
        return M, n_inl

    def update(self, frame_bgr: np.ndarray) -> TrackResult:
        """喂入一帧，返回该帧相对参考帧的变换。

        跟踪策略（对周期性纹理友好）：
        1. 逐帧 LK 光流（真实帧 -> 真实帧）估计相邻帧的相对运动，复合到累计变换上；
        2. 周期性用 ORB 直接估计“当前帧 <- 参考帧”作为锚点，抑制累计漂移；
        3. 失锁时也走 ORB 重定位。

        说明：曾尝试“把参考帧按预测变换重采样后直接与当前帧配准（免累积漂移）”，
        但工件表面存在强周期性纹理（成排焊盘 / FPC 椭圆孔），预测稍有偏差时光流就会
        锁定到相邻周期上并指数发散，实测不可用，故采用本方案。
        """
        t_start = time.perf_counter()
        gray = self._prepare(frame_bgr)
        t_prep = time.perf_counter()

        matrix = self.matrix
        ok, inliers, reanchored = False, 0, False
        new_pts: np.ndarray | None = None
        t_lk = t_pred = t_prep

        # 1) 相邻帧光流
        if (
            self._prev_gray is not None
            and self._prev_pts is not None
            and len(self._prev_pts) >= self.min_inliers
        ):
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, self._prev_pts, None, **self._lk_params
            )
            t_lk = time.perf_counter()
            if nxt is not None and status is not None:
                sel = status.reshape(-1) == 1
                src = self._prev_pts[sel]
                dst = nxt.reshape(-1, 2)[sel]
                if len(src) >= self.min_inliers:
                    step, n_inl = self._estimate_model(src, dst, self.ransac_threshold)
                    if step is not None and n_inl >= self.min_inliers:
                        candidate = _compose(step, self.matrix)
                        if _sane_step(candidate, self.matrix):
                            matrix = candidate
                            ok = True
                            inliers = n_inl
                            new_pts = dst

        # 2) 周期锚定 / 失锁重定位（失锁期间按时间节流，不再每帧跑 ORB）
        self.frame_index += 1
        now_mono = time.monotonic()
        lost_due = (not ok and self.fail_streak >= self.lost_patience
                    and (now_mono - self._last_direct_t)
                    >= self.reanchor_lost_interval_s)
        periodic = (self.reanchor_interval > 0
                    and self.frame_index % self.reanchor_interval == 0
                    and (now_mono - self._last_direct_t) >= 0.05)
        need_anchor = lost_due or periodic
        if need_anchor:
            self._last_direct_t = now_mono
            direct, n_inl = self._estimate_direct(gray)
            if direct is not None and n_inl >= self.min_inliers:
                ref_matrix = matrix if ok else self.matrix
                if ok or _sane_step(direct, ref_matrix, max_translation=400.0):
                    matrix = direct
                    inliers = n_inl
                    ok = True
                    reanchored = True
                    new_pts = None  # 特征点基于旧视角，作废重检
        t_end = time.perf_counter()
        t_pred = t_lk

        self.matrix = matrix
        self.fail_streak = 0 if ok else self.fail_streak + 1

        if new_pts is None or len(new_pts) < self.min_points:
            new_pts = self._detect_points(gray)

        self._prev_gray = gray
        self._prev_pts = new_pts
        self.last_track_ms = (t_end - t_start) * 1000.0
        self.breakdown = {
            "prepare": (t_prep - t_start) * 1000.0,
            "lk": (t_lk - t_prep) * 1000.0,
            "fit+anchor": (t_end - t_lk) * 1000.0,
            "total": self.last_track_ms,
        }
        return TrackResult(
            matrix=matrix, ok=ok, inliers=inliers,
            point_count=0 if new_pts is None else len(new_pts),
            reanchored=reanchored,
        )

    # ------------------------------------------------- 坐标转换 / 稳像重采样
    def _to_ref_matrix(self, frame_shape: tuple[int, ...]) -> np.ndarray:
        """把『原始分辨率当前帧』重采样到『检测分辨率参考视角』的变换。"""
        s = np.eye(3, dtype=np.float64)
        s[0, 0] = s[1, 1] = self.scale
        return _compose(_invert(self.matrix), s)

    def frame_to_ref_matrix(self) -> np.ndarray:
        """原始像素坐标下 **当前帧 -> 参考帧** 的 3x3 变换（用于透视矫正）。"""
        s = self.scale
        S = np.diag([s, s, 1.0]).astype(np.float64)
        Si = np.diag([1.0 / s, 1.0 / s, 1.0]).astype(np.float64)
        return Si @ _as3x3(_invert(self.matrix)) @ S

    def ref_to_frame_matrix(self) -> np.ndarray:
        """原始像素坐标下 **参考帧 -> 当前帧** 的 3x3 变换。"""
        s = self.scale
        S = np.diag([s, s, 1.0]).astype(np.float64)
        Si = np.diag([1.0 / s, 1.0 / s, 1.0]).astype(np.float64)
        return Si @ _as3x3(self.matrix) @ S

    def warp_to_reference(self, frame_bgr: np.ndarray) -> np.ndarray:
        """把当前帧（原始分辨率）重采样到参考帧视角（检测分辨率）。"""
        return _warp(frame_bgr, self._to_ref_matrix(frame_bgr.shape), self.ref_size)

    to_reference = warp_to_reference  # 语义化别名

    def ref_rect_to_frame(self, x: float, y: float, w: float, h: float) -> np.ndarray:
        """参考帧原始像素坐标下的矩形 -> 当前帧原始像素坐标，返回 4x2 顶点。"""
        pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)
        return _apply(self.matrix, pts * self.scale) / self.scale

    def ref_points_to_frame(self, pts_xy) -> np.ndarray:
        """参考帧原始像素坐标下的点集 -> 当前帧原始像素坐标。"""
        pts = np.asarray(pts_xy, dtype=np.float32) * self.scale
        return _apply(self.matrix, pts) / self.scale

    def frame_points_to_ref(self, pts_xy) -> np.ndarray:
        """当前帧原始像素坐标下的点集 -> 参考帧原始像素坐标。"""
        pts = np.asarray(pts_xy, dtype=np.float32) * self.scale
        return _apply(_invert(self.matrix), pts) / self.scale

    def ref_rect_det(self, x: float, y: float, w: float, h: float) -> tuple[int, int, int, int]:
        """参考帧原始像素矩形 -> 检测分辨率下的整数矩形。"""
        return (
            int(round(x * self.scale)), int(round(y * self.scale)),
            int(round(w * self.scale)), int(round(h * self.scale)),
        )

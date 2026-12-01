"""边角定位（Anchor）：让「预设模板」自动贴合检测到的工件。

用途
----
同一套配置要复用到不同型号 / 不同摆放的电池包时，硬编码点位会失配。
本模块在**稳像参考视图**里做特征匹配，求出「模板坐标 -> 当前坐标」的相似变换，
再把所有预设区域按这个变换等比缩放套入。

与 SceneTracker 的分工
----------------------
* ``SceneTracker``：消除**镜头**漂移（手持拍摄的平移/旋转/缩放）；
* ``CornerAnchor``：消除**工件**与模板之间的差异（换型号、换摆位、尺寸不同）。

为什么不用「四角模板匹配」
--------------------------
实测发现：工业画面里成排的焊盘 / 网格是**强重复纹理**，小模板匹配会出现大量同分峰值
（在合成测试里 4 个角全部匹配到错误位置，得分仍高达 0.99）。因此本模块改用
ORB 特征 + RANSAC 相似变换——特征点具有唯一性，重复纹理不会造成系统性错配。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .detector_blocks import Param


@dataclass
class AnchorResult:
    matrix: np.ndarray | None       # 3x3：模板参考坐标 -> 当前参考坐标
    scores: list = field(default_factory=list)
    found: int = 0                  # 内点数
    scale: float = 1.0
    ok: bool = False

    def describe(self) -> str:
        if not self.ok:
            return f"未定位（内点 {self.found}）"
        return f"已定位 内点 {self.found}，缩放 {self.scale:.3f}"


class CornerAnchor:
    """基于 ORB 特征匹配的模板贴合定位器。

    参数
    ----
    anchor_quad:
        模板四角（**原始参考帧像素坐标**，顺序：左上、右上、右下、左下）。
        同时用于限定"只在工件范围内找特征"。
    scale:
        参考视图相对原图的缩放倍率（与 SceneTracker 一致）。
    """

    params = [
        Param("features", "特征点数量上限", "int", 900, 100, 4000, 50),
        Param("min_inliers", "最少内点数", "int", 18, 6, 200, 2,
              help="内点太少说明匹配不可信，本次结果丢弃"),
        Param("interval", "定位间隔(帧)", "int", 10, 1, 120, 1),
        Param("max_scale", "允许的最大缩放", "float", 1.6, 1.05, 3.0, 0.05),
        Param("max_step", "单次定位允许缩放跳变", "float", 1.25, 1.02, 2.0, 0.01),
        Param("max_residual", "允许的残差(像素)", "float", 6.0, 1.0, 40.0, 0.5,
              help="内点拟合残差超过该值则丢弃本次结果"),
        Param("mask_margin", "特征范围外扩(像素)", "int", 40, 0, 400, 10,
              help="只在锚点四边形外扩这么多像素内找特征，避免背景干扰"),
    ]

    def __init__(self, anchor_quad: list, scale: float = 1.0, params: dict | None = None) -> None:
        self.scale = float(scale)
        self.p = {pa.key: pa.default for pa in self.params}
        if params:
            self.p.update({k: v for k, v in params.items() if k in self.p})
        self.quad_full = np.array(anchor_quad, dtype=np.float32)
        self.quad_view = self.quad_full * self.scale
        self._orb = cv2.ORB_create(int(self.p["features"]))
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref_kp = None
        self.ref_desc = None
        self._mask = None
        self._frame = 0
        self._scale = 1.0
        self.last: AnchorResult = AnchorResult(None)

    # ------------------------------------------------------------------ 初始化
    def _build_mask(self, shape: tuple) -> np.ndarray:
        m = np.zeros(shape, np.uint8)
        x0, y0 = self.quad_view.min(axis=0)
        x1, y1 = self.quad_view.max(axis=0)
        mg = float(self.p["mask_margin"]) * self.scale
        cv2.rectangle(m, (int(max(0, x0 - mg)), int(max(0, y0 - mg))),
                      (int(min(shape[1] - 1, x1 + mg)), int(min(shape[0] - 1, y1 + mg))),
                      255, -1)
        return m

    def set_reference(self, ref_view_bgr: np.ndarray) -> None:
        gray = cv2.cvtColor(ref_view_bgr, cv2.COLOR_BGR2GRAY)
        self._orb = cv2.ORB_create(int(self.p["features"]))
        self._mask = self._build_mask(gray.shape)
        self.ref_kp, self.ref_desc = self._orb.detectAndCompute(gray, self._mask)

    # ------------------------------------------------------------------ 定位
    def update(self, view_bgr: np.ndarray, force: bool = False) -> AnchorResult:
        self._frame += 1
        if not force and (self._frame % max(1, int(self.p["interval"]))) != 0:
            return self.last
        if self.ref_desc is None:
            self.set_reference(view_bgr)
            return self.last
        gray = cv2.cvtColor(view_bgr, cv2.COLOR_BGR2GRAY)
        if self._mask is None or self._mask.shape != gray.shape:
            self._mask = self._build_mask(gray.shape)
        kp, desc = self._orb.detectAndCompute(gray, self._mask)
        if desc is None or len(kp) < int(self.p["min_inliers"]):
            self.last = AnchorResult(None, [], 0, 1.0, False)
            return self.last
        matches = self._bf.match(self.ref_desc, desc)
        if len(matches) < int(self.p["min_inliers"]):
            self.last = AnchorResult(None, [], 0, 1.0, False)
            return self.last
        matches = sorted(matches, key=lambda m: m.distance)[:400]
        src = np.float32([self.ref_kp[m.queryIdx].pt for m in matches])
        dst = np.float32([kp[m.trainIdx].pt for m in matches])
        A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0, maxIters=3000,
                                             confidence=0.995)
        if A is None or inl is None:
            self.last = AnchorResult(None, [], 0, 1.0, False)
            return self.last
        n_inl = int(inl.sum())
        if n_inl < int(self.p["min_inliers"]):
            self.last = AnchorResult(None, [], n_inl, 1.0, False)
            return self.last

        H = np.vstack([A, [0, 0, 1]])
        s = float(np.hypot(A[0, 0], A[1, 0]))
        lim = float(self.p["max_scale"])
        step = float(self.p["max_step"])
        if not (1.0 / lim <= s <= lim):
            self.last = AnchorResult(None, [], n_inl, s, False)
            return self.last
        if not (self._scale / step <= s <= self._scale * step):
            self.last = AnchorResult(None, [], n_inl, s, False)
            return self.last
        # 内点残差
        src_h = np.hstack([src[inl.reshape(-1) > 0].astype(np.float64),
                           np.ones((n_inl, 1))])
        proj = src_h @ H.T
        proj = proj[:, :2] / proj[:, 2:3]
        dst_in = dst[inl.reshape(-1) > 0].astype(np.float64)
        resid = float(np.mean(np.linalg.norm(proj - dst_in, axis=1))) if n_inl else 99.0
        if resid > float(self.p["max_residual"]):
            self.last = AnchorResult(None, [], n_inl, s, False)
            return self.last

        self._scale = s
        self.last = AnchorResult(H, [1.0 - resid / max(1.0, float(self.p["max_residual"]))],
                                 n_inl, s, True)
        return self.last

    # ------------------------------------------------------------------ 坐标应用
    def to_full(self) -> np.ndarray:
        """返回「原始参考帧坐标」下的模板 -> 当前 变换。"""
        if not self.last.ok or self.last.matrix is None:
            return np.eye(3, dtype=np.float64)
        s = self.scale
        S = np.diag([s, s, 1.0])
        Si = np.diag([1.0 / s, 1.0 / s, 1.0])
        return Si @ self.last.matrix @ S

    # 兼容旧命名
    to_view = to_full

    def transform_points(self, pts: list) -> np.ndarray:
        arr = np.array(pts, dtype=np.float64).reshape(-1, 2)
        M = self.to_full()
        hom = np.hstack([arr, np.ones((len(arr), 1))])
        out = hom @ M.T
        return (out[:, :2] / out[:, 2:3]).astype(np.float32)

    @classmethod
    def schema(cls) -> dict:
        return {"id": "corners", "name": "边角特征定位",
                "desc": "ORB 特征匹配后等比缩放套入模板",
                "params": [p.__dict__ for p in cls.params]}


def describe_params() -> str:
    return "\n".join(f"{p.label}={p.default}（{p.help}）" for p in CornerAnchor.params)


if __name__ == "__main__":
    print(describe_params())

"""ROI 配置：四边形 ROI、工件平面透视矫正、矫正空间下的矩形索引。

设计要点（按“贴合实物平面”的思路）：
- 所有 ROI 以**四边形**形式定义在参考帧坐标系（用户标注图经单应映射得到，
  天然带透视/倾斜）。
- 取工件平面的四边形，求单应矩阵把该平面**透视矫正成正视图**（消除倾斜），
  所有判定都在矫正图中以轴对齐矩形进行——既准确又便于统计。
- 显示时再把矫正空间的矩形映射回当前帧，画出贴合实物平面的斜四边形。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


def quad_corners(x: float, y: float, w: float, h: float) -> np.ndarray:
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


@dataclass
class QuadRoi:
    """一个四边形 ROI。"""

    name: str
    quad: np.ndarray                     # 4x2，参考帧原始像素坐标
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.quad, dtype=np.float32)
        if arr.size != 8:
            raise ValueError(
                f"ROI {self.name or '?'} 需要 4 个点（8 个坐标），"
                f"实际 {arr.size} 个")
        self.quad = arr.reshape(4, 2)

    def rect_in(self, H: np.ndarray) -> tuple[int, int, int, int]:
        """在本四边形自身矫正到轴对齐时，返回其在矫正图中的矩形。"""
        pts = self.quad.reshape(-1, 1, 2)
        mapped = cv2.perspectiveTransform(pts.astype(np.float32), H).reshape(-1, 2)
        x0, y0 = mapped.min(axis=0)
        x1, y1 = mapped.max(axis=0)
        return int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0))


class PlaneHomography:
    """只描述「工件平面 -> 矫正图」的单应，不依赖任何 ROI 列表。

    单独抽出来是因为平面本身就是被检测的对象：配置台需要能改它（顶面四点），
    而 :class:`RoiConfig` 只能从 roi.json 里读一份写死的平面。
    """

    def __init__(self, board_quad, rect_size=(1300, 430)) -> None:
        arr = np.asarray(board_quad, dtype=np.float32)
        if arr.size != 8:
            raise ValueError(
                f"主工作面 ROI 需要 4 个点（8 个坐标），实际 {arr.size} 个")
        self.board_quad = arr.reshape(4, 2)
        self.rect_size = (int(rect_size[0]), int(rect_size[1]))
        rw, rh = self.rect_size
        self.H_board = cv2.getPerspectiveTransform(
            self.board_quad, np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]])
        )
        self.H_board_inv = np.linalg.inv(self.H_board)

    # ------------------------------------------------------- 坐标变换与绘制
    def to_rectified(self, frame_bgr: np.ndarray, frame_to_ref: np.ndarray) -> np.ndarray:
        """把当前帧按「工件平面正视图」重采样（透视矫正）。

        ``frame_to_ref`` 为原始像素坐标下『当前帧 -> 参考帧』的 3x3 变换。
        """
        W = self.H_board @ frame_to_ref
        return cv2.warpPerspective(
            frame_bgr, W, self.rect_size,
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )

    def rect_quad_in_ref(self, rect: tuple, pad: int = 0) -> np.ndarray:
        """矫正图中的矩形 -> 参考帧坐标四边形（即"按平面形变"后的形状）。"""
        x, y, w, h = rect
        x -= pad
        y -= pad
        w += 2 * pad
        h += 2 * pad
        pts = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H_board_inv).reshape(-1, 2)

    def ref_quad_in_rect(self, quad_xy) -> np.ndarray:
        """参考帧坐标四边形 -> 矫正图坐标。"""
        pts = np.asarray(quad_xy, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H_board).reshape(-1, 2)

    def info(self) -> str:
        return (f"平面四边形 {np.round(self.board_quad, 1).tolist()} "
                f"矫正图 {self.rect_size[0]}x{self.rect_size[1]}")


class RoiConfig(PlaneHomography):
    """ROI 配置与坐标变换工具。"""

    def __init__(self, data: dict, path: str | None = None) -> None:
        self.data = data
        self.path = path
        self.reference_time: float = float(data.get("reference_time", 0.0))
        self.frame_size = tuple(data.get("frame_size", (1920, 1080)))
        board = (data.get("roi_main_board") or {}).get("quad") or []
        super().__init__(board, tuple(data.get("rectified_size", (1300, 430))))

        self.rings: list[QuadRoi] = [
            QuadRoi(f"R{r['row']}C{r['col']}", np.array(r["quad"], dtype=np.float32), r)
            for r in data["roi_weld_rings"]
        ]
        self.ring_rows: int = int(data.get("grid", {}).get("rows", 4))
        self.ring_cols: int = int(data.get("grid", {}).get("cols", 13))
        self.corners: list[QuadRoi] = [
            QuadRoi(c.get("name", f"角{i}"), np.array(c["quad"], dtype=np.float32))
            for i, c in enumerate(data["roi_corners"])
        ]
        self.long_edges: list[QuadRoi] = [
            QuadRoi(e.get("name", f"长边{i}"), np.array(e["quad"], dtype=np.float32))
            for i, e in enumerate(data["roi_long_edges"])
        ]
        # 贴纸残留用的长边带：比 long_edges 更贴导轨（含朝面板中心的一侧余量）。
        # 缺省时退回 long_edges，旧标定文件不用改也能跑。
        sticker_src = data.get("roi_long_sticker") or data["roi_long_edges"]
        self.long_sticker: list[QuadRoi] = [
            QuadRoi(e.get("name", f"长边{i}"), np.array(e["quad"], dtype=np.float32))
            for i, e in enumerate(sticker_src)
        ]
        # 吸尘清扫面/禁区（可选）：缺省=整幅矫正图，即工件平面
        self.vacuum_surface: list[QuadRoi] = [
            QuadRoi(q.get("name", f"清扫面{i}"), np.array(q["quad"], dtype=np.float32))
            for i, q in enumerate(data.get("roi_vacuum_surface", []) or [])
        ]
        self.vacuum_keepout: list[QuadRoi] = [
            QuadRoi(q.get("name", f"禁区{i}"), np.array(q["quad"], dtype=np.float32))
            for i, q in enumerate(data.get("roi_vacuum_keepout", []) or [])
        ]

        # 每个焊环在矫正图中的轴对齐矩形
        self.ring_rects = [r.rect_in(self.H_board) for r in self.rings]

    # ------------------------------------------------------------------ 载入
    @classmethod
    def load(cls, path: str | Path) -> "RoiConfig":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f), str(path))

    # ------------------------------------------------------- 坐标变换与绘制
    def quad_to_frame(self, quad: np.ndarray, ref_to_frame: np.ndarray) -> np.ndarray:
        """参考帧坐标下的四边形 -> 当前帧坐标（用于叠加显示）。"""
        pts = quad.reshape(-1, 1, 2).astype(np.float32)
        return cv2.perspectiveTransform(pts, ref_to_frame).reshape(-1, 2)

    def info(self) -> str:
        return (f"ROI: 焊环 {len(self.rings)} ({self.ring_rows}x{self.ring_cols})，"
                f"四角 {len(self.corners)}，长边 {len(self.long_edges)}"
                f"（贴纸带 {len(self.long_sticker)}），"
                f"矫正图 {self.rect_size[0]}x{self.rect_size[1]}")

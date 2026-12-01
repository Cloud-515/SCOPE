"""区域框的纯几何编辑（无 GUI 依赖，可单独测试）。

坐标约定
--------
* 所有 ``points`` 都是 **参考帧原始像素坐标**，形状 ``[[x, y], ...]``。
* 手柄命名：``v0..vN`` 是顶点，``e0..eN`` 是第 i 条边（顶点 i -> i+1）的中点。
* 屏幕/视图换算由调用方负责；这里只做参考帧空间里的拖拽数学。

设计要点
--------
* 轴对齐矩形：8 个手柄，拖角改两条边，拖边只沿边法线移动，框始终保持矩形。
* 任意四边形（焊环那种带轻微旋转的框）：拖角改单个顶点，拖边沿边法线平移整条边。
* Shift 保持宽高比、Alt 以中心缩放只对**轴对齐矩形**生效；旋转四边形按自由顶点编辑。
"""
from __future__ import annotations

import math

import numpy as np

MIN_SIZE = 4.0          # 区域最小宽/高（参考帧像素）
_EPS = 1e-6
_RECT_TOL = 0.75        # 判定轴对齐的容差（像素）


# --------------------------------------------------------------------- 基础几何
def as_points(points) -> np.ndarray:
    """统一转成 float64 的 (N, 2) 数组。"""
    return np.asarray(points, dtype=np.float64).reshape(-1, 2)


def bbox(points) -> tuple:
    """返回 (x0, y0, x1, y1)。"""
    p = as_points(points)
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def bbox_wh(points) -> tuple:
    """返回 (x, y, w, h)。"""
    x0, y0, x1, y1 = bbox(points)
    return x0, y0, x1 - x0, y1 - y0


def center(points) -> tuple:
    p = as_points(points)
    c = p.mean(axis=0)
    return float(c[0]), float(c[1])


def polygon_area(points) -> float:
    """鞋带公式，返回绝对值面积。"""
    p = as_points(points)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)


def point_in_polygon(xy, points) -> bool:
    """射线法；边界上也算命中。"""
    px, py = float(xy[0]), float(xy[1])
    p = as_points(points)
    n = len(p)
    if n < 3:
        return False
    inside = False
    for i in range(n):
        x1, y1 = p[i]
        x2, y2 = p[(i + 1) % n]
        # 边界：投影在线段上且距离足够小
        dx, dy = x2 - x1, y2 - y1
        seg2 = dx * dx + dy * dy
        if seg2 > _EPS:
            t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg2))
            qx, qy = x1 + t * dx, y1 + t * dy
            if (px - qx) ** 2 + (py - qy) ** 2 <= 1e-6:
                return True
        if (y1 > py) != (y2 > py):
            xin = x1 + (py - y1) * dx / (dy if abs(dy) > _EPS else _EPS)
            if px < xin:
                inside = not inside
    return inside


def _orient(a, b, c) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _on_segment(a, b, c) -> bool:
    return (min(a[0], b[0]) - _EPS <= c[0] <= max(a[0], b[0]) + _EPS
            and min(a[1], b[1]) - _EPS <= c[1] <= max(a[1], b[1]) + _EPS)


def segments_intersect(p1, p2, p3, p4) -> bool:
    """两条线段是否相交（含端点接触）。"""
    d1 = _orient(p3, p4, p1)
    d2 = _orient(p3, p4, p2)
    d3 = _orient(p1, p2, p3)
    d4 = _orient(p1, p2, p4)
    if ((d1 > _EPS and d2 < -_EPS) or (d1 < -_EPS and d2 > _EPS)) and \
       ((d3 > _EPS and d4 < -_EPS) or (d3 < -_EPS and d4 > _EPS)):
        return True
    if abs(d1) <= _EPS and _on_segment(p3, p4, p1):
        return True
    if abs(d2) <= _EPS and _on_segment(p3, p4, p2):
        return True
    if abs(d3) <= _EPS and _on_segment(p1, p2, p3):
        return True
    if abs(d4) <= _EPS and _on_segment(p1, p2, p4):
        return True
    return False


def self_intersecting(points) -> bool:
    """多边形是否存在非相邻边相交。"""
    p = as_points(points)
    n = len(p)
    if n < 4:
        return False
    for i in range(n):
        a1, a2 = p[i], p[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            b1, b2 = p[j], p[(j + 1) % n]
            if segments_intersect(a1, a2, b1, b2):
                return True
    return False


def valid(points, min_size: float = MIN_SIZE) -> bool:
    """区域是否仍然是一个可用的简单多边形。"""
    p = as_points(points)
    if len(p) < 3:
        return False
    x0, y0, x1, y1 = bbox(p)
    if x1 - x0 < min_size or y1 - y0 < min_size:
        return False
    if polygon_area(p) < min_size * min_size * 0.5:
        return False
    return not self_intersecting(p)


def sanitize_points(points, width: float | None = None, height: float | None = None,
                    min_size: float = MIN_SIZE):
    """钳制到画面内并校验；非法返回 ``None``（调用方应保留上一个有效值）。"""
    p = as_points(points).copy()
    if width is not None and width > 0:
        p[:, 0] = np.clip(p[:, 0], 0.0, max(0.0, float(width) - 1.0))
    if height is not None and height > 0:
        p[:, 1] = np.clip(p[:, 1], 0.0, max(0.0, float(height) - 1.0))
    if not valid(p, min_size):
        return None
    return p.tolist()


# --------------------------------------------------------------------- 手柄
def handle_points(points) -> list:
    """返回 ``[(key, x, y), ...]``：先 4 个顶点，再 4 个边中点。"""
    p = as_points(points)
    n = len(p)
    out = []
    for i in range(n):
        out.append((f"v{i}", float(p[i, 0]), float(p[i, 1])))
    for i in range(n):
        q = p[(i + 1) % n]
        out.append((f"e{i}", float((p[i, 0] + q[0]) * 0.5),
                    float((p[i, 1] + q[1]) * 0.5)))
    return out


def hit_handle(points, xy, tol: float):
    """命中最近的手柄；顶点比边中点优先（避免边中点抢角点）。"""
    px, py = float(xy[0]), float(xy[1])
    best = None
    best_d = float(tol)
    for key, hx, hy in handle_points(points):
        d = math.hypot(hx - px, hy - py)
        if key.startswith("v"):
            d -= 0.75          # 角点略占优
        if d <= best_d:
            best_d = d
            best = key
    return best


# --------------------------------------------------------------------- 矩形判定
def as_rect(points, tol: float = _RECT_TOL):
    """4 点且严格轴对齐时返回 ``(x0, y0, x1, y1)``，否则 ``None``。"""
    p = as_points(points)
    if len(p) != 4:
        return None
    x0, y0, x1, y1 = bbox(p)
    if x1 - x0 < tol or y1 - y0 < tol:
        return None
    for x, y in p:
        if not ((abs(x - x0) <= tol or abs(x - x1) <= tol)
                and (abs(y - y0) <= tol or abs(y - y1) <= tol)):
            return None
    return x0, y0, x1, y1


def _corner_role(point, rect) -> tuple:
    """点相对原始矩形是 (左/右, 上/下)。"""
    x0, y0, x1, y1 = rect
    x, y = float(point[0]), float(point[1])
    return (abs(x - x0) <= abs(x - x1), abs(y - y0) <= abs(y - y1))


def _parse_handle(handle: str) -> tuple:
    return handle[0], int(handle[1:])


# --------------------------------------------------------------------- 拖拽
def translate_points(points, dx: float, dy: float) -> list:
    p = as_points(points) + np.array([float(dx), float(dy)], dtype=np.float64)
    return p.tolist()


def apply_handle_drag(points, handle: str, start_xy, cur_xy,
                      keep_aspect: bool = False, from_center: bool = False) -> list:
    """把手柄从 ``start_xy`` 拖到 ``cur_xy``，返回新的参考帧点集。

    ``handle`` 为 ``None`` 时表示拖框体（整体平移）。
    """
    p = as_points(points)
    delta = as_points([cur_xy])[0] - as_points([start_xy])[0]
    if not handle:
        return translate_points(p, delta[0], delta[1])
    rect = as_rect(p)
    if rect is not None:
        return _apply_rect_drag(p, rect, handle, delta, keep_aspect, from_center)
    return _apply_generic_drag(p, handle, delta)


def _apply_generic_drag(p: np.ndarray, handle: str, delta: np.ndarray) -> list:
    """任意四边形：顶点自由拖，边沿法线平移。"""
    kind, idx = _parse_handle(handle)
    n = len(p)
    out = p.copy()
    if kind == "v":
        out[idx] = p[idx] + delta
        return out.tolist()
    j = (idx + 1) % n
    edge = p[j] - p[idx]
    norm = np.array([-edge[1], edge[0]], dtype=np.float64)
    length = float(np.linalg.norm(norm))
    if length < _EPS:
        return out.tolist()
    norm /= length
    d = float(np.dot(delta, norm))
    out[idx] = p[idx] + norm * d
    out[j] = p[j] + norm * d
    return out.tolist()


def _apply_rect_drag(p: np.ndarray, rect, handle: str, delta: np.ndarray,
                     keep_aspect: bool, from_center: bool) -> list:
    """轴对齐矩形：保持矩形，支持 Shift 等比 / Alt 中心缩放。"""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    aspect = w / h if h > _EPS else 1.0
    kind, idx = _parse_handle(handle)
    dx, dy = float(delta[0]), float(delta[1])
    driven = None          # "w" / "h" / "both"
    anchor_top = True      # keep_aspect 时用于锚定另一维

    if kind == "v":
        left, top = _corner_role(p[idx], rect)
        if from_center:
            if left:
                x0 += dx
                x1 -= dx
            else:
                x1 += dx
                x0 -= dx
            if top:
                y0 += dy
                y1 -= dy
            else:
                y1 += dy
                y0 -= dy
        else:
            if left:
                x0 += dx
            else:
                x1 += dx
            if top:
                y0 += dy
            else:
                y1 += dy
        driven = "both"
        anchor_top = top
    else:
        a, b = p[idx], p[(idx + 1) % len(p)]
        horizontal = abs(a[1] - b[1]) <= abs(a[0] - b[0])
        if horizontal:
            mid_y = (a[1] + b[1]) * 0.5
            top = abs(mid_y - y0) <= abs(mid_y - y1)
            anchor_top = top
            if from_center:
                if top:
                    y0 += dy
                    y1 -= dy
                else:
                    y1 += dy
                    y0 -= dy
            else:
                if top:
                    y0 += dy
                else:
                    y1 += dy
            driven = "h"
        else:
            mid_x = (a[0] + b[0]) * 0.5
            left = abs(mid_x - x0) <= abs(mid_x - x1)
            if from_center:
                if left:
                    x0 += dx
                    x1 -= dx
                else:
                    x1 += dx
                    x0 -= dx
            else:
                if left:
                    x0 += dx
                else:
                    x1 += dx
            driven = "w"

    # 归一化方向（拖过头时交换）
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0

    # Shift 等比：只对边手柄生效（角手柄保持自由拖动）
    if keep_aspect and kind == "e" and driven in ("w", "h"):
        if driven == "w":
            new_w = max(MIN_SIZE, x1 - x0)
            new_h = new_w / max(aspect, _EPS)
            if from_center:
                cy = (y0 + y1) * 0.5
                y0, y1 = cy - new_h * 0.5, cy + new_h * 0.5
            elif anchor_top:
                y1 = y0 + new_h
            else:
                y0 = y1 - new_h
        else:
            new_h = max(MIN_SIZE, y1 - y0)
            new_w = new_h * aspect
            if from_center:
                cx = (x0 + x1) * 0.5
                x0, x1 = cx - new_w * 0.5, cx + new_w * 0.5
            else:
                x1 = x0 + new_w

    # 最小尺寸
    if x1 - x0 < MIN_SIZE:
        if from_center:
            cx = (x0 + x1) * 0.5
            x0, x1 = cx - MIN_SIZE * 0.5, cx + MIN_SIZE * 0.5
        else:
            x1 = x0 + MIN_SIZE
    if y1 - y0 < MIN_SIZE:
        if from_center:
            cy = (y0 + y1) * 0.5
            y0, y1 = cy - MIN_SIZE * 0.5, cy + MIN_SIZE * 0.5
        else:
            y1 = y0 + MIN_SIZE

    # 按原始点的角色写回，保持点的顺序
    out = []
    for q in p:
        left, top = _corner_role(q, rect)
        out.append([x0 if left else x1, y0 if top else y1])
    return out


# --------------------------------------------------------------------- 坐标换算
def _as3x3(matrix) -> np.ndarray:
    """接受 2x3（仿射）或 3x3（单应），统一补成 3x3。"""
    M = np.asarray(matrix, dtype=np.float64)
    if M.shape == (2, 3):
        return np.vstack([M, [0.0, 0.0, 1.0]])
    if M.shape == (3, 3):
        return M
    raise ValueError(f"需要 2x3 或 3x3 变换矩阵，实际 {M.shape}")


def _apply_matrix(points, matrix, scale: float = 1.0) -> np.ndarray:
    """应用 2x3/3x3 变换；``matrix`` 定义在检测分辨率下（点先乘 scale）。"""
    p = as_points(points) * float(scale)
    hom = np.hstack([p, np.ones((len(p), 1), dtype=np.float64)])
    out = hom @ _as3x3(matrix).T
    denom = out[:, 2:3]
    denom[np.abs(denom) < _EPS] = _EPS
    return (out[:, :2] / denom) / float(scale)


def ref_points_to_frame(points, matrix, scale: float = 1.0) -> np.ndarray:
    """参考帧原始像素 -> 当前帧原始像素（matrix 为 tracker.matrix）。"""
    return _apply_matrix(points, matrix, scale)


def frame_points_to_ref(points, matrix, scale: float = 1.0) -> np.ndarray:
    """当前帧原始像素 -> 参考帧原始像素。"""
    return _apply_matrix(points, np.linalg.inv(_as3x3(matrix)), scale)


def apply_homography(points, H) -> np.ndarray:
    """应用 2x3/3x3 单应（如 roi.H_board）。"""
    p = as_points(points)
    hom = np.hstack([p, np.ones((len(p), 1), dtype=np.float64)])
    out = hom @ _as3x3(H).T
    denom = out[:, 2:3]
    denom[np.abs(denom) < _EPS] = _EPS
    return out[:, :2] / denom


def ref_points_to_rect(points, H) -> np.ndarray:
    return apply_homography(points, H)


def rect_points_to_ref(points, H) -> np.ndarray:
    return apply_homography(points, np.linalg.inv(_as3x3(H)))


def round_points(points, ndigits: int = 1) -> list:
    return [[round(float(x), ndigits), round(float(y), ndigits)]
            for x, y in as_points(points)]

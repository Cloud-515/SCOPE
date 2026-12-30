#!/usr/bin/env python
"""生成 3D 打印用六棱台帽（STL）+ 对应哑光贴纸图（PNG/PDF）。

几何与 ``gen_markers.py --mode crown`` / ``gen_tool_board.py --crown``
使用同一套参数：底口/顶面对边、斜面角 β、斜面码边长、顶码边长。
区别：

- 纸折版是展开图；这里直接输出一个带壁厚、顶面、贴码浅凹槽的六棱台壳；
- 外表面（贴纸面）几何与 Board 完全一致，贴纸贴在凹槽里，面基本齐平；
- 斜面/顶面码的白色静区按纸折版的规则取，放不下时会自动收窄静区
  （不低于 ``--min-quiet-mm``），并在说明里写明实际值；
- 可选 ``--inner-bottom-across-flats-mm`` 按工具端实测对边反推底口外径
  （注意这会改变外表面参数，Board 必须用脚本打印的新底口对边重出）。

用法::

    # 默认参数（45°，底口 65.5 / 顶面 40，斜面码 12mm，顶码 23mm）
    python tools/gen_crown_stl.py --pdf

    # 60° 斜面 + 19mm 侧码（和纸折版 60° 参数一致）
    python tools/gen_crown_stl.py --facet-angle-deg 60 --bevel-edge-mm 19 \
        --wall-mm 2.0 --recess-depth-mm 0.25 --pdf

    # 按目标内腔底口对边 66.0mm（= 工具实测 65.0 + 2×0.5 配合间隙）反推
    python tools/gen_crown_stl.py --inner-bottom-across-flats-mm 66.0 --pdf

输出（默认在 out/crown_stl/）：
- ``crown_<底口>x<顶面>_<β>deg.stl`` 二进制 STL，单位 mm，+Z 朝帽顶，
  z=0 为帽底边（与 Board 原点 bottomCenter 一致）；
- ``crown_..._stickers.png`` / ``.pdf`` 对应的 7 张平面贴纸（A4 100% 打印）；
- ``crown_....txt`` 中文说明：内腔尺寸、贴纸方向、打印建议、Board 生成命令。
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scope.marker_tool import FAMILIES, family_info  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_markers import _write_png, _write_text  # noqa: E402
from print_sheets import (  # noqa: E402
    A4_PORTRAIT_MM, _draw_marker, _px_per_mm, _text, save_pdf_a4,
)

SQRT3 = math.sqrt(3.0)
TAN30 = math.tan(math.pi / 6.0)            # 1/sqrt(3)
HEX_AREA_FACTOR = 2.0 * SQRT3              # 正六边形面积 = 2*sqrt(3)*apothem^2
TOP_SQUARE_FACTOR = (1.0 + SQRT3) / 4.0    # 轴对齐方块角点在六边形面法向投影系数


# ------------------------------------------------------------------ 参数/Layout
def compute_crown_layout(
        family: str = "aruco4x4_50",
        bottom_across_flats_mm: float = 65.5,
        top_across_flats_mm: float = 40.0,
        facet_angle_deg: float = 45.0,
        bevel_edge_mm: float = 12.0,
        top_edge_mm: float = 23.0,
        bevel_start_id: int = 1,
        top_id: int = 0,
        wall_mm: float = 2.0,
        recess_depth_mm: float = 0.25,
        recess_margin_mm: float = 0.25,
        recess_wall_min_mm: float = 0.5,
        min_quiet_mm: float = 1.0,
        inner_bottom_across_flats_mm: float | None = None) -> dict:
    """校验参数并算出 3D 壳体 / 贴纸 / 凹槽的全部尺寸。"""
    fam = family_info(family)
    if not (math.isfinite(facet_angle_deg)
            and 10.0 <= facet_angle_deg <= 75.0):
        raise ValueError("斜面角 β 必须在 10~75° 之间。")
    if not (math.isfinite(top_across_flats_mm) and top_across_flats_mm > 0):
        raise ValueError("顶面对边必须大于 0。")
    if not (math.isfinite(wall_mm) and wall_mm > 0):
        raise ValueError("壁厚必须大于 0。")
    if not (math.isfinite(recess_depth_mm) and recess_depth_mm > 0):
        raise ValueError("凹槽深度必须大于 0。")
    if not (math.isfinite(recess_margin_mm) and recess_margin_mm >= 0):
        raise ValueError("凹槽余量不能为负。")
    if not (math.isfinite(recess_wall_min_mm) and recess_wall_min_mm >= 0):
        raise ValueError("凹槽到边最小壁厚不能为负。")
    if not (math.isfinite(min_quiet_mm) and min_quiet_mm > 0):
        raise ValueError("最小静区必须大于 0。")
    if not (math.isfinite(bevel_edge_mm) and bevel_edge_mm > 0
            and math.isfinite(top_edge_mm) and top_edge_mm > 0):
        raise ValueError("标记边长必须大于 0。")
    if bevel_start_id < 0 or bevel_start_id + 5 > int(fam["max_id"]):
        raise ValueError(
            f"斜面标记 ID 超出范围（0~{fam['max_id']}）。")
    if top_id < 0 or top_id > int(fam["max_id"]):
        raise ValueError(f"顶码 ID 超出范围（0~{fam['max_id']}）。")
    if bevel_start_id <= top_id <= bevel_start_id + 5:
        raise ValueError("顶码 ID 不能和斜面标记 ID 重复。")
    if recess_depth_mm >= wall_mm - 1e-6:
        raise ValueError(
            f"凹槽深度 {recess_depth_mm:g} mm 必须小于壁厚 {wall_mm:g} mm。")

    beta = math.radians(facet_angle_deg)
    sin_b, cos_b, tan_b, cot_b = (math.sin(beta), math.cos(beta),
                                  math.tan(beta), 1.0 / math.tan(beta))

    af0_input = float(bottom_across_flats_mm)
    if inner_bottom_across_flats_mm is not None:
        if not (math.isfinite(inner_bottom_across_flats_mm)
                and inner_bottom_across_flats_mm > 0):
            raise ValueError("内腔底口对边必须大于 0。")
        # 内腔底口 apothem = r0 - wall/sin(beta)
        r0 = inner_bottom_across_flats_mm / 2.0 + wall_mm / sin_b
        af0 = 2.0 * r0
    else:
        if not (math.isfinite(bottom_across_flats_mm)
                and bottom_across_flats_mm > 0):
            raise ValueError("底口对边必须大于 0。")
        r0 = af0_input / 2.0
        af0 = af0_input

    r1 = top_across_flats_mm / 2.0
    if not (af0 > top_across_flats_mm):
        raise ValueError(
            f"底口对边（外表面 {af0:.2f} mm）必须大于顶面对边 "
            f"{top_across_flats_mm:.2f} mm。")

    h = (r0 - r1) * tan_b
    slant = (r0 - r1) / cos_b
    wb = 2.0 * r0 * TAN30          # 底边六边形边长
    wt = 2.0 * r1 * TAN30          # 顶边六边形边长

    # 内腔（沿斜面向内偏 wall 的法向厚度）
    a0_in = r0 - wall_mm / sin_b
    inner_height = h - wall_mm
    if inner_height <= 0.5:
        raise ValueError(
            f"轴向高度 h={h:.2f} mm 不够：壁厚 {wall_mm:g} mm 后内腔高度"
            f"只剩 {inner_height:.2f} mm。请减小壁厚或增大底/顶对边差。")
    a_top_in = r0 - inner_height * cot_b - wall_mm / sin_b
    if a0_in <= 0.5 or a_top_in <= 0.5:
        raise ValueError(
            f"内腔太小（底口对边 {2 * a0_in:.2f} mm，顶处 {2 * a_top_in:.2f} mm）；"
            "壁厚相对六棱台过大，请减小壁厚或增大底/顶对边差。")

    # ---- 斜面贴纸/凹槽：放在斜高正中，四周至少留 recess_wall_min
    k = cos_b / SQRT3
    bmax_facet = min(
        slant - 2.0 * recess_wall_min_mm,
        (wt + k * slant - 2.0 * recess_wall_min_mm) / (1.0 + k))
    if bmax_facet <= bevel_edge_mm + 2.0 * recess_margin_mm + 2.0 * min_quiet_mm:
        need_slant = (bevel_edge_mm + 2.0 * recess_margin_mm
                      + 2.0 * min_quiet_mm)
        raise ValueError(
            f"斜面放不下斜面码：{bevel_edge_mm:g} mm 码 + 凹槽余量 "
            f"{recess_margin_mm:g} + 静区（最小 {min_quiet_mm:g}）需要 "
            f"{need_slant:.2f} mm，当前斜面只有 {slant:.2f} mm / "
            f"可用宽度 {bmax_facet:.2f} mm。请减小码边长或增大底/顶对边差。")
    quiet_bevel_nom = max(2.0, bevel_edge_mm / 8.0)
    quiet_bevel_fit = (bmax_facet - 2.0 * recess_margin_mm
                       - bevel_edge_mm) / 2.0
    quiet_bevel = min(quiet_bevel_nom, quiet_bevel_fit)
    if quiet_bevel < min_quiet_mm - 1e-9:
        raise ValueError(
            f"斜面静区只剩 {quiet_bevel:.2f} mm（要求 ≥ {min_quiet_mm:g} mm）。")
    sticker_bevel = bevel_edge_mm + 2.0 * quiet_bevel
    recess_bevel = sticker_bevel + 2.0 * recess_margin_mm

    # ---- 顶面贴纸/凹槽：方块角点投影到六边形面法向不超过 r1 - wall_min
    bmax_top = (r1 - recess_wall_min_mm) / TOP_SQUARE_FACTOR
    if bmax_top <= top_edge_mm + 2.0 * recess_margin_mm + 2.0 * min_quiet_mm:
        raise ValueError(
            f"顶面放不下顶码：{top_edge_mm:g} mm 码 + 凹槽余量需要 "
            f"{top_edge_mm + 2.0 * recess_margin_mm + 2.0 * min_quiet_mm:.2f} mm，"
            f"顶面最多 {bmax_top:.2f} mm。请减小顶码边长或增大顶面对边。")
    quiet_top_nom = max(2.0, top_edge_mm / 10.0)
    quiet_top_fit = (bmax_top - 2.0 * recess_margin_mm - top_edge_mm) / 2.0
    quiet_top = min(quiet_top_nom, quiet_top_fit)
    if quiet_top < min_quiet_mm - 1e-9:
        raise ValueError(
            f"顶码静区只剩 {quiet_top:.2f} mm（要求 ≥ {min_quiet_mm:g} mm）。")
    sticker_top = top_edge_mm + 2.0 * quiet_top
    recess_top = sticker_top + 2.0 * recess_margin_mm

    r_mid = (r0 + r1) / 2.0
    z_mid = h / 2.0
    return {
        "family": family,
        "dictionary": fam["dictionary"],
        "family_display": fam["display"],
        "id_max": int(fam["max_id"]),
        "bottom_across_flats_mm": af0,
        "bottom_across_flats_input_mm": af0_input,
        "inner_bottom_across_flats_mm_requested": inner_bottom_across_flats_mm,
        "top_across_flats_mm": top_across_flats_mm,
        "facet_angle_deg": facet_angle_deg,
        "marker_normal_tilt_deg": 90.0 - facet_angle_deg,
        "bevel_edge_mm": bevel_edge_mm,
        "top_edge_mm": top_edge_mm,
        "bevel_start_id": bevel_start_id,
        "top_id": top_id,
        "wall_mm": wall_mm,
        "recess_depth_mm": recess_depth_mm,
        "recess_margin_mm": recess_margin_mm,
        "recess_wall_min_mm": recess_wall_min_mm,
        "min_quiet_mm": min_quiet_mm,
        "r0": r0, "r1": r1, "r_mid": r_mid, "z_mid": z_mid,
        "height_mm": h, "slant_mm": slant,
        "bottom_side_mm": wb, "top_side_mm": wt,
        "bevel_quiet_mm": quiet_bevel,
        "bevel_quiet_nominal_mm": quiet_bevel_nom,
        "bevel_quiet_reduced": quiet_bevel < quiet_bevel_nom - 1e-9,
        "sticker_bevel_mm": sticker_bevel,
        "recess_bevel_mm": recess_bevel,
        "top_quiet_mm": quiet_top,
        "top_quiet_nominal_mm": quiet_top_nom,
        "top_quiet_reduced": quiet_top < quiet_top_nom - 1e-9,
        "sticker_top_mm": sticker_top,
        "recess_top_mm": recess_top,
        "inner_bottom_across_flats_mm": 2.0 * a0_in,
        "inner_top_across_flats_mm": 2.0 * a_top_in,
        "inner_height_mm": inner_height,
        "inner_taper_per_mm": 2.0 * cot_b,
        "a0_in": a0_in, "a_top_in": a_top_in,
        "beta_rad": beta,
    }


# ------------------------------------------------------------------ 网格工具
class _MeshBuilder:
    def __init__(self) -> None:
        self.vertices: list[tuple] = []
        self._vmap: dict[tuple, int] = {}
        self.triangles: list[tuple] = []

    def vertex(self, p) -> int:
        key = (round(float(p[0]), 4), round(float(p[1]), 4),
               round(float(p[2]), 4))
        idx = self._vmap.get(key)
        if idx is None:
            idx = len(self.vertices)
            self._vmap[key] = idx
            self.vertices.append(key)
        return idx

    def triangle(self, a, b, c, hint) -> None:
        ia, ib, ic = self.vertex(a), self.vertex(b), self.vertex(c)
        if ia == ib or ib == ic or ia == ic:
            return
        pa = np.asarray(self.vertices[ia], np.float64)
        pb = np.asarray(self.vertices[ib], np.float64)
        pc = np.asarray(self.vertices[ic], np.float64)
        n = np.cross(pb - pa, pc - pa)
        if float(np.linalg.norm(n)) < 1e-10:
            raise ValueError(
                f"网格出现退化三角形：{tuple(pa)} {tuple(pb)} {tuple(pc)}")
        if float(np.dot(n, np.asarray(hint, np.float64))) < 0:
            ib, ic = ic, ib
        self.triangles.append((ia, ib, ic))

    def quad(self, a, b, c, d, hint) -> None:
        self.triangle(a, b, c, hint)
        self.triangle(a, c, d, hint)

    def polygon(self, pts, hint) -> None:
        pts = list(pts)
        if len(pts) < 3:
            return
        for i in range(1, len(pts) - 1):
            self.triangle(pts[0], pts[i], pts[i + 1], hint)


# ------------------------------------------------------------------ 2D 三角化
def _cross2(a, b, c) -> float:
    return ((b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0]))


def _poly_area2(poly) -> float:
    s = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def _inside_convex_ccw(poly, p, eps: float = 1e-9) -> bool:
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < -eps:
            return False
    return True


def _strictly_inside_convex_ccw(poly, p, eps: float = 1e-9) -> bool:
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) <= eps:
            return False
    return True


def _point_in_tri(p, a, b, c, eps: float = 1e-9) -> bool:
    d1 = _cross2(a, b, p)
    d2 = _cross2(b, c, p)
    d3 = _cross2(c, a, p)
    return d1 >= -eps and d2 >= -eps and d3 >= -eps


def _triangulate_with_hole(outer, hole):
    """凸外圈 + 凸内孔（都在平面内、严格包含）的三角化。

    通过“桥”把内孔接在外圈上得到弱简单多边形，再做耳切。
    返回三角形坐标三元组列表；全部在输入 2D 坐标系下保持外圈 CCW 方向。
    """
    outer = [tuple(map(float, p)) for p in outer]
    hole = [tuple(map(float, p)) for p in hole]
    if _poly_area2(outer) < 0:
        outer = outer[::-1]
    if _poly_area2(hole) < 0:
        hole = hole[::-1]

    # 找最短可见桥：外圈顶点 O_i 与孔顶点 H_j
    best = None
    for i, po in enumerate(outer):
        for j, ph in enumerate(hole):
            seg = (po[0] - ph[0], po[1] - ph[1])
            ok = True
            for t in (0.01, 0.1, 0.5, 0.9):
                p = (ph[0] + seg[0] * t, ph[1] + seg[1] * t)
                if not _inside_convex_ccw(outer, p):
                    ok = False
                    break
                if _strictly_inside_convex_ccw(hole, p):
                    ok = False
                    break
            if not ok:
                continue
            d2 = seg[0] * seg[0] + seg[1] * seg[1]
            if best is None or d2 < best[0]:
                best = (d2, i, j)
    if best is None:
        raise ValueError("无法在凸外圈和凸内孔之间找到连接桥。")
    _, i, j = best
    m = len(hole)
    hole_cw = [hole[(j - k) % m] for k in range(m + 1)]
    poly = []
    for k in range(len(outer)):
        idx = (i + k) % len(outer)
        poly.append(outer[idx])
        if k == 0:
            poly.extend(hole_cw)
            poly.append(outer[idx])

    # 耳切（弱简单多边形；忽略与三角形顶点重合的重复点）
    tris = []
    guard = 0
    while len(poly) > 3:
        guard += 1
        if guard > 10000:
            raise ValueError("多边形耳切失败（死循环）。")
        n = len(poly)
        dedup = False
        for k in range(n):
            a, b = poly[k], poly[(k + 1) % n]
            if abs(a[0] - b[0]) < 1e-12 and abs(a[1] - b[1]) < 1e-12:
                del poly[(k + 1) % n]
                dedup = True
                break
        if dedup:
            continue
        found = False
        for k in range(n):
            a = poly[(k - 1) % n]
            b = poly[k]
            c = poly[(k + 1) % n]
            if _cross2(a, b, c) <= 1e-12:
                continue
            blocked = False
            for q in poly:
                if (abs(q[0] - a[0]) < 1e-12 and abs(q[1] - a[1]) < 1e-12) or \
                   (abs(q[0] - b[0]) < 1e-12 and abs(q[1] - b[1]) < 1e-12) or \
                   (abs(q[0] - c[0]) < 1e-12 and abs(q[1] - c[1]) < 1e-12):
                    continue
                if _point_in_tri(q, a, b, c):
                    blocked = True
                    break
            if blocked:
                continue
            tris.append((a, b, c))
            del poly[k]
            found = True
            break
        if not found:
            raise ValueError(
                f"耳切找不到耳朵（剩余 {len(poly)} 点）：{poly}")
    if len(poly) == 3 and abs(_cross2(poly[0], poly[1], poly[2])) > 1e-12:
        tris.append((poly[0], poly[1], poly[2]))
    return tris


# ------------------------------------------------------------------ 3D 壳体
def _facet_basis(i: int, beta: float):
    theta = math.radians(60.0 * i)
    hx, hy = math.cos(theta), math.sin(theta)
    h_i = np.array([hx, hy, 0.0])
    t_i = np.array([-hy, hx, 0.0])
    U_i = np.array([-math.cos(beta) * hx, -math.cos(beta) * hy,
                    math.sin(beta)])
    N_i = np.array([math.sin(beta) * hx, math.sin(beta) * hy,
                    math.cos(beta)])
    return h_i, t_i, U_i, N_i


def _hex_ring(apothem: float, z: float):
    radius = 2.0 * apothem / SQRT3
    pts = []
    for j in range(6):
        ang = math.radians(30.0 + 60.0 * j)
        pts.append((radius * math.cos(ang), radius * math.sin(ang), z))
    return pts


def build_crown_mesh(layout: dict) -> dict:
    """按 layout 生成封闭三角网格（单位 mm）。返回 vertices/triangles/volume。"""
    mb = _MeshBuilder()
    r0 = layout["r0"]
    r1 = layout["r1"]
    beta = layout["beta_rad"]
    S = layout["slant_mm"]
    h = layout["height_mm"]
    wb = layout["bottom_side_mm"]
    wt = layout["top_side_mm"]
    depth = layout["recess_depth_mm"]
    b_bevel = layout["recess_bevel_mm"]
    b_top = layout["recess_top_mm"]

    # 共享环：外底/外顶/内底/内顶
    OB = _hex_ring(r0, 0.0)
    OT = _hex_ring(r1, h)
    IB = _hex_ring(layout["a0_in"], 0.0)
    IT = _hex_ring(layout["a_top_in"], layout["inner_height_mm"])

    # ---- 6 个外斜面（带矩形凹槽）
    for i in range(6):
        h_i, t_i, U_i, N_i = _facet_basis(i, beta)
        O_i = r0 * h_i

        def P(u, v, off=0.0):
            return O_i + u * t_i + v * U_i - off * N_i

        outer2 = [(-wb / 2.0, 0.0), (wb / 2.0, 0.0),
                  (wt / 2.0, S), (-wt / 2.0, S)]
        half = b_bevel / 2.0
        vc = S / 2.0
        hole2 = [(-half, vc - half), (half, vc - half),
                 (half, vc + half), (-half, vc + half)]
        # 外表面（梯形 - 凹槽孔）
        for a, b, c in _triangulate_with_hole(outer2, hole2):
            mb.triangle(P(*a), P(*b), P(*c), N_i)
        # 凹槽底
        floor = [P(u, v, depth) for u, v in hole2]
        mb.polygon(floor, N_i)
        # 凹槽四壁
        for k in range(4):
            u0, v0 = hole2[k]
            u1, v1 = hole2[(k + 1) % 4]
            A, B = P(u0, v0), P(u1, v1)
            A2, B2 = P(u0, v0, depth), P(u1, v1, depth)
            mid = (P(u0, v0) + P(u1, v1)) / 2.0
            hint = P(0.0, S / 2.0) - mid
            mb.quad(A, B, B2, A2, hint)

    # ---- 外顶面（六边形 - 方形凹槽）
    top_outer = [(x, y) for x, y, _ in OT]
    at = b_top / 2.0
    top_hole = [(-at, -at), (at, -at), (at, at), (-at, at)]
    for a, b, c in _triangulate_with_hole(top_outer, top_hole):
        mb.triangle((a[0], a[1], h), (b[0], b[1], h), (c[0], c[1], h),
                    (0.0, 0.0, 1.0))
    top_floor = [(x, y, h - depth) for x, y in top_hole]
    mb.polygon(top_floor, (0.0, 0.0, 1.0))
    for k in range(4):
        x0, y0 = top_hole[k]
        x1, y1 = top_hole[(k + 1) % 4]
        A = (x0, y0, h)
        B = (x1, y1, h)
        A2 = (x0, y0, h - depth)
        B2 = (x1, y1, h - depth)
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        hint = (-mx, -my, 0.0)
        mb.quad(A, B, B2, A2, hint)

    # ---- 底圈环形面（朝 -Z）
    for j in range(6):
        k = (j + 1) % 6
        mb.quad(OB[j], OB[k], IB[k], IB[j], (0.0, 0.0, -1.0))

    # ---- 内腔 6 个斜面（朝内，-N_i）
    for i in range(6):
        _h_i, _t_i, _U_i, N_i = _facet_basis(i, beta)
        j0 = (i - 1) % 6
        j1 = i % 6
        mb.quad(IB[j0], IB[j1], IT[j1], IT[j0], -N_i)

    # ---- 内腔顶面（朝 -Z）
    h_in = layout["inner_height_mm"]
    center_top = (0.0, 0.0, h_in)
    for j in range(6):
        k = (j + 1) % 6
        mb.triangle(center_top, IT[j], IT[k], (0.0, 0.0, -1.0))

    verts = np.asarray(mb.vertices, np.float64)
    tris = np.asarray(mb.triangles, np.int64)
    # 拓扑检查：每条边恰好被两个三角形共享
    edge_count: dict = {}
    for tri in tris:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (min(int(a), int(b)), max(int(a), int(b)))
            edge_count[key] = edge_count.get(key, 0) + 1
    bad = [k for k, v in edge_count.items() if v != 2]
    if bad:
        raise ValueError(f"网格不是封闭流形：{len(bad)} 条边共享次数≠2")
    # 有向体积（法向朝外时应为正）
    volume = 0.0
    for a, b, c in tris:
        pa, pb, pc = verts[a], verts[b], verts[c]
        volume += float(np.dot(pa, np.cross(pb, pc))) / 6.0
    # 理论体积
    v_outer = HEX_AREA_FACTOR * h / 3.0 * (r0 * r0 + r0 * r1 + r1 * r1)
    a0i, ati = layout["a0_in"], layout["a_top_in"]
    v_inner = (HEX_AREA_FACTOR * h_in / 3.0
               * (a0i * a0i + a0i * ati + ati * ati))
    v_recess = 6.0 * (b_bevel ** 2) * depth + (b_top ** 2) * depth
    volume_expected = v_outer - v_inner - v_recess
    return {
        "vertices": verts,
        "triangles": tris,
        "volume_mm3": volume,
        "volume_expected_mm3": volume_expected,
        "edges": len(edge_count),
    }


def write_binary_stl(path: str, vertices: np.ndarray,
                     triangles: np.ndarray, header: str = "") -> str:
    """写二进制 STL（mm）。"""
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    verts = np.asarray(vertices, np.float64)
    tris = np.asarray(triangles, np.int64)
    head = (header or "SCOPE crown").encode("ascii", errors="replace")[:80]
    head = head.ljust(80, b"\0")
    with open(path, "wb") as f:
        f.write(head)
        f.write(struct.pack("<I", int(len(tris))))
        for tri in tris:
            a, b, c = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            n = np.cross(b - a, c - a)
            length = float(np.linalg.norm(n))
            if length > 0:
                n = n / length
            f.write(struct.pack(
                "<12fH", float(n[0]), float(n[1]), float(n[2]),
                float(a[0]), float(a[1]), float(a[2]),
                float(b[0]), float(b[1]), float(b[2]),
                float(c[0]), float(c[1]), float(c[2]), 0))
    return path


# ------------------------------------------------------------------ 贴纸图
def _to_px_safe(point_mm, s):
    return (int(round(point_mm[0] * s)), int(round(point_mm[1] * s)))


def create_crown_sticker_sheet(layout: dict, dpi: int = 300) -> np.ndarray:
    """生成 A4 纵向贴纸图：6 张斜面贴纸 + 1 张顶面贴纸（图案正放）。"""
    dpi = int(np.clip(dpi, 72, 1200))
    s = _px_per_mm(dpi)
    width = int(round(A4_PORTRAIT_MM[0] * s))
    height = int(round(A4_PORTRAIT_MM[1] * s))
    canvas = np.full((height, width), 255, np.uint8)

    fam = layout["family"]
    bevel_ids = [layout["bevel_start_id"] + i for i in range(6)]
    top_id = layout["top_id"]
    sb = layout["sticker_bevel_mm"]
    st = layout["sticker_top_mm"]
    edge_b = layout["bevel_edge_mm"]
    quiet_b = layout["bevel_quiet_mm"]
    edge_t = layout["top_edge_mm"]
    quiet_t = layout["top_quiet_mm"]

    _text(canvas,
          f"{layout['family_display']} - crown stickers - A4 210x297 mm",
          12.0, 14.0, 3.4, 0, s, max_width_mm=186.0)
    _text(canvas,
          f"print 100% / {dpi} DPI - bevel {layout['facet_angle_deg']:g} deg - "
          f"bevel edge {edge_b:g} mm (sticker {sb:.2f}) / "
          f"top edge {edge_t:g} mm (sticker {st:.2f})",
          12.0, 21.0, 2.7, 60, s, max_width_mm=186.0)
    _text(canvas,
          f"IDs: bevel {bevel_ids[0]}-{bevel_ids[-1]}, top {top_id}; "
          "bevel: pattern UP toward cap top; top: pattern BOTTOM toward ID "
          f"{bevel_ids[0]} (+X)",
          12.0, 27.0, 2.7, 60, s, max_width_mm=186.0)

    # 贴纸格：3 列 x 2 行 + 底部居中顶码
    max_b = max(sb, st)
    row0_y = 46.0 + max_b / 2.0
    row_sep = max_b + 16.0
    row1_y = row0_y + row_sep
    top_y = row1_y + max_b / 2.0 + 16.0 + st / 2.0
    if top_y + st / 2.0 > 225.0:
        raise ValueError("贴纸布局超出 A4 页面（码太大）；请减小码边长。")
    col_xs = [38.0, 105.0, 172.0]

    def draw_sticker(mid, edge, quiet, side, cx, cy, label):
        _draw_marker(canvas, fam, mid, edge, quiet, (cx, cy), s, 0.0)
        # 灰框 = 贴纸裁切边界（静区外沿），在静区之外，不影响解码
        h2 = side / 2.0
        p0 = (int(round((cx - h2) * s)), int(round((cy - h2) * s)))
        p1 = (int(round((cx + h2) * s)), int(round((cy + h2) * s)))
        cv2.rectangle(canvas, p0, p1, 150, max(1, int(round(0.1 * s))),
                      cv2.LINE_AA)
        _text(canvas, label, cx - side / 2.0, cy + side / 2.0 + 5.0,
              2.7, 0, s, max_width_mm=56.0)

    for idx, mid in enumerate(bevel_ids):
        col = idx % 3
        row = idx // 3
        cy = row0_y + row * row_sep
        draw_sticker(
            mid, edge_b, quiet_b, sb, col_xs[col], cy,
            f"ID {mid} bevel {quiet_b:.2f}/{edge_b:g}")

    draw_sticker(
        top_id, edge_t, quiet_t, st, 105.0, top_y,
        f"ID {top_id} TOP  up=-X / down=ID {bevel_ids[0]} (+X)")

    # 说明 / 50mm 尺
    note_y = 232.0
    notes = [
        "Cut along the grey square (white quiet border is inside).",
        f"Bevel sticker: printed top edge -> cap top face. "
        f"Top sticker: printed bottom edge -> bevel ID {bevel_ids[0]} (+X).",
        f"Recess in STL: bevel {layout['recess_bevel_mm']:.2f} mm, "
        f"top {layout['recess_top_mm']:.2f} mm; depth "
        f"{layout['recess_depth_mm']:g} mm.",
        "Matte sticker / matte photo paper; avoid glossy tape and glare.",
    ]
    for note in notes:
        _text(canvas, note, 12.0, note_y, 2.7, 0, s, max_width_mm=186.0)
        note_y += 5.6

    rx, ry = 12.0, 272.0
    cv2.line(canvas, _to_px_safe((rx, ry), s),
             _to_px_safe((rx + 50.0, ry), s), 0, 2)
    for mm in range(0, 51, 5):
        tick = (4.0 if mm % 10 == 0 else 2.5) * s
        x = int(round((rx + mm) * s))
        y = int(round(ry * s))
        cv2.line(canvas, (x, int(round(y - tick))),
                 (x, int(round(y + tick))), 0, 1)
    _text(canvas, "50 mm check ruler", 66.0, ry + 2.0, 3.0, 0, s)
    return canvas


# ------------------------------------------------------------------ 说明文本
def crown_stl_instructions(layout: dict, stl_path: str,
                           sheet_path: str, pdf_path: str = "") -> str:
    af0 = layout["bottom_across_flats_mm"]
    af1 = layout["top_across_flats_mm"]
    beta = layout["facet_angle_deg"]
    quiet_notes = []
    if layout["bevel_quiet_reduced"]:
        quiet_notes.append(
            f"斜面静区由名义 {layout['bevel_quiet_nominal_mm']:.2f} mm "
            f"收窄为 {layout['bevel_quiet_mm']:.2f} mm")
    if layout["top_quiet_reduced"]:
        quiet_notes.append(
            f"顶面静区由名义 {layout['top_quiet_nominal_mm']:.2f} mm "
            f"收窄为 {layout['top_quiet_mm']:.2f} mm")
    lines = [
        "SCOPE 六棱台帽 3D 打印件 + 贴纸说明",
        "=" * 46,
        f"字典：{layout['dictionary']}；斜面 ID {layout['bevel_start_id']}~"
        f"{layout['bevel_start_id'] + 5}（θ=0,60,...,300°），"
        f"顶码 ID {layout['top_id']}",
        "",
        "一、外形参数（与 Board 一致；z=0 为帽底边）",
        f"  外表面底口对边：{af0:.2f} mm（r0={layout['r0']:.3f}）",
        f"  外表面顶面对边：{af1:.2f} mm（r1={layout['r1']:.3f}）",
        f"  斜面角 β：{beta:g}°（斜面与水平面夹角；标记法线相对水平面 "
        f"{layout['marker_normal_tilt_deg']:g}°）",
        f"  轴向高 h：{layout['height_mm']:.2f} mm；斜高 S："
        f"{layout['slant_mm']:.2f} mm",
        f"  斜面标记中心：r={layout['r_mid']:.2f} mm, z="
        f"{layout['z_mid']:.2f} mm；顶码中心：r=0, z={layout['height_mm']:.2f} mm",
        f"  壁厚：{layout['wall_mm']:g} mm；凹槽深："
        f"{layout['recess_depth_mm']:g} mm；凹槽余量："
        f"{layout['recess_margin_mm']:g} mm/边",
        "",
        "二、内腔尺寸（工具端要伸进去的部分请对照这里）",
        f"  内腔底口对边：{layout['inner_bottom_across_flats_mm']:.2f} mm",
        f"  内腔顶处对边：{layout['inner_top_across_flats_mm']:.2f} mm"
        f"（内腔高 {layout['inner_height_mm']:.2f} mm 处封顶）",
        f"  内腔向上收口：每深入 1 mm，对边缩小 "
        f"{layout['inner_taper_per_mm']:.2f} mm。",
    ]
    if layout["inner_bottom_across_flats_mm_requested"] is not None:
        lines.append(
            f"  注：按请求的内腔底口对边 "
            f"{layout['inner_bottom_across_flats_mm_requested']:.2f} mm "
            f"反推，外表面底口对边已由 {layout['bottom_across_flats_input_mm']:.2f} "
            f"改为 {af0:.2f} mm；Board 必须用新的外表面底口对边生成。")
    lines += [
        "  请确认工具伸入的最大深度内，工具外径 < 对应高度的内腔对边。",
        "  若纸折版底口原本能套住工具：把内腔底口对边设为「工具实测对边 + "
        "2×(0.3~0.5) mm 单边间隙」，",
        "  用 --inner-bottom-across-flats-mm 重出（外表面底口会同步变大，"
        "Board 用新值重出）。",
        "",
        "三、贴纸与凹槽",
        f"  斜面贴纸：边长 {layout['sticker_bevel_mm']:.2f} mm"
        f"（黑边 {layout['bevel_edge_mm']:g} + 静区 "
        f"{layout['bevel_quiet_mm']:.2f}×2）；凹槽 "
        f"{layout['recess_bevel_mm']:.2f} mm",
        f"  顶面贴纸：边长 {layout['sticker_top_mm']:.2f} mm"
        f"（黑边 {layout['top_edge_mm']:g} + 静区 "
        f"{layout['top_quiet_mm']:.2f}×2）；凹槽 "
        f"{layout['recess_top_mm']:.2f} mm",
        f"  方向：斜面贴纸图案上方朝帽顶面；顶面贴纸图案下方朝斜面 ID "
        f"{layout['bevel_start_id']}（+X 方向，即 az=0° 的斜面）。",
        "  贴纸请用哑光不干胶/相纸，100% 打印；裁切后贴进凹槽，"
        "黑边不要超出静区。",
    ]
    if quiet_notes:
        lines.append("  注意：" + "；".join(quiet_notes) + "。")
    lines += [
        "",
        "四、打印建议",
        "  - 材料：白色/浅灰哑光 PLA/PETG 或光敏树脂；不要用亮面黑/透明料。",
        "  - 摆放：帽底开口朝下贴热床打印，外斜面无悬垂，顶面是小桥接；"
        "清理凹槽内毛刺/支撑残料。",
        "  - 层高 0.12~0.2 mm；壁厚/填充保证帽体刚性，装工具后不能变形。",
        "  - 安装：帽底边顶在工具台阶面上（z=0），加顶丝/抱箍/胶固定，"
        "使用中不能转动或上下窜动。",
        "",
        "五、Board 生成命令（打印后请用卡尺实测边长/对边/高度再改参数）",
        f"  python tools/gen_tool_board.py --crown --family {layout['family']} \\",
        f"      --bottom-across-flats-mm {af0:g} "
        f"--top-across-flats-mm {af1:g} \\",
        f"      --facet-angle-deg {beta:g} "
        f"--bevel-edge-mm {layout['bevel_edge_mm']:g} "
        f"--top-edge-mm {layout['top_edge_mm']:g} \\",
        f"      --bevel-start-id {layout['bevel_start_id']} "
        f"--top-id {layout['top_id']} \\",
        "      --out config/tools/driver_crown_board.json",
        "",
        "输出文件：",
        f"  STL：{os.path.abspath(stl_path)}",
        f"  贴纸图：{os.path.abspath(sheet_path)}",
    ]
    if pdf_path:
        lines.append(f"  贴纸 PDF：{os.path.abspath(pdf_path)}")
    return "\n".join(lines)


# ------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="生成 3D 打印六棱台帽 STL + 贴纸图（与 crown Board 参数一致）")
    ap.add_argument("--family", default="aruco4x4_50", choices=list(FAMILIES))
    ap.add_argument("--bottom-across-flats-mm", type=float, default=65.5,
                    help="外表面底口对边（与 Board/纸折展开图一致；默认 65.5）")
    ap.add_argument("--top-across-flats-mm", type=float, default=40.0,
                    help="外表面顶面对边（默认 40）")
    ap.add_argument("--facet-angle-deg", type=float, default=45.0,
                    help="斜面与水平面夹角 β（10~75，默认 45）")
    ap.add_argument("--bevel-edge-mm", type=float, default=12.0,
                    help="斜面码黑边边长（默认 12）")
    ap.add_argument("--top-edge-mm", type=float, default=23.0,
                    help="顶码黑边边长（默认 23）")
    ap.add_argument("--bevel-start-id", type=int, default=1)
    ap.add_argument("--top-id", type=int, default=0)
    ap.add_argument("--wall-mm", type=float, default=2.0,
                    help="壳体壁厚（沿斜面法向，默认 2.0）")
    ap.add_argument("--recess-depth-mm", type=float, default=0.25,
                    help="贴纸凹槽深度（默认 0.25，约等于贴纸厚度）")
    ap.add_argument("--recess-margin-mm", type=float, default=0.25,
                    help="凹槽相对贴纸的每边余量（默认 0.25）")
    ap.add_argument("--recess-wall-min-mm", type=float, default=0.5,
                    help="凹槽到斜面/顶面边缘的最小剩余壁厚（默认 0.5）")
    ap.add_argument("--min-quiet-mm", type=float, default=1.0,
                    help="静区允许收窄的下限（默认 1.0）")
    ap.add_argument("--inner-bottom-across-flats-mm", type=float, default=None,
                    help="按目标内腔底口对边反推外表面底口对边"
                         "（会改变外表面几何，Board 需用新值重出）")
    ap.add_argument("--out", default=None,
                    help="STL 输出路径（默认 out/crown_stl/crown_<底口>x<顶面>_<β>deg.stl）")
    ap.add_argument("--sheet-out", default=None,
                    help="贴纸 PNG 输出路径（默认与 STL 同前缀 + _stickers.png）")
    ap.add_argument("--pdf", action="store_true", help="同时输出 A4 贴纸 PDF")
    ap.add_argument("--dpi", type=int, default=300, help="贴纸图 DPI（默认 300）")
    args = ap.parse_args(argv)

    try:
        layout = compute_crown_layout(
            family=args.family,
            bottom_across_flats_mm=args.bottom_across_flats_mm,
            top_across_flats_mm=args.top_across_flats_mm,
            facet_angle_deg=args.facet_angle_deg,
            bevel_edge_mm=args.bevel_edge_mm,
            top_edge_mm=args.top_edge_mm,
            bevel_start_id=args.bevel_start_id,
            top_id=args.top_id,
            wall_mm=args.wall_mm,
            recess_depth_mm=args.recess_depth_mm,
            recess_margin_mm=args.recess_margin_mm,
            recess_wall_min_mm=args.recess_wall_min_mm,
            min_quiet_mm=args.min_quiet_mm,
            inner_bottom_across_flats_mm=args.inner_bottom_across_flats_mm)
        mesh = build_crown_mesh(layout)
        sheet = create_crown_sticker_sheet(layout, dpi=args.dpi)
    except ValueError as exc:
        print(f"参数/几何错误：{exc}")
        return 2

    if args.out:
        stl_path = os.path.abspath(args.out)
    else:
        stl_path = os.path.join(
            ROOT, "out", "crown_stl",
            f"crown_{layout['bottom_across_flats_mm']:g}x"
            f"{layout['top_across_flats_mm']:g}_"
            f"{layout['facet_angle_deg']:g}deg.stl")
    prefix = os.path.splitext(stl_path)[0]
    sheet_path = (os.path.abspath(args.sheet_out) if args.sheet_out
                  else prefix + "_stickers.png")
    txt_path = os.path.splitext(sheet_path)[0] + ".txt"
    pdf_path = (os.path.splitext(sheet_path)[0] + ".pdf"
                if args.pdf else "")

    write_binary_stl(stl_path, mesh["vertices"], mesh["triangles"],
                     header="SCOPE crown " + layout["dictionary"])
    _write_png(sheet_path, sheet, dpi=args.dpi)
    if pdf_path:
        save_pdf_a4(pdf_path, sheet, landscape=False, dpi=args.dpi)
    _write_text(txt_path, crown_stl_instructions(
        layout, stl_path, sheet_path, pdf_path))

    print(f"已生成 STL：{stl_path}")
    print(f"  三角面 {len(mesh['triangles'])}，顶点 {len(mesh['vertices'])}，"
          f"体积 {mesh['volume_mm3']:.1f} mm³"
          f"（理论 {mesh['volume_expected_mm3']:.1f}）")
    print(f"  外表面底口对边 {layout['bottom_across_flats_mm']:.2f} mm / "
          f"顶面对边 {layout['top_across_flats_mm']:.2f} mm / "
          f"斜面角 {layout['facet_angle_deg']:g}° / 高 "
          f"{layout['height_mm']:.2f} mm")
    print(f"  内腔底口对边 {layout['inner_bottom_across_flats_mm']:.2f} mm，"
          f"顶处 {layout['inner_top_across_flats_mm']:.2f} mm")
    print(f"已生成贴纸图：{sheet_path}")
    if pdf_path:
        print(f"已生成贴纸 PDF：{pdf_path}")
    print(f"已生成说明：{txt_path}")
    print("提醒：贴纸按 100% 打印并量 50mm 尺；贴之前用卡尺实测黑边/对边，"
          "再按 txt 里的命令重出 Board。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

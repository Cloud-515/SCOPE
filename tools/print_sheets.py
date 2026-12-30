"""可打印装配图：竖直侧带 / 六棱台帽（β 可调、可双联） / A4 PDF。

移植自 C# 的 ``SideBandSheetGenerator`` / ``CrownSheetGenerator`` /
``PrintSheetPdf``。两份图都是 **A4、300 DPI、100% 打印** 的物理图纸：

- 竖直侧带（A4 横向 297×210）：按工具身实测周长生成一条带，绕一圈贴；
  标记上边缘朝工具 +Z；接缝放背面；
- 六棱台帽（A4 纵向 210×297）：中央顶面六边形 + 6 个梯形斜面，
  斜面角 β 可选 10~75°（默认 45°），沿实线裁剪、沿虚线折 β，扣在圆柱端部；
  每页可放 1 个（单网）或 2 个（上下双联）；
- PDF：页面框固定 A4，打印时选“实际大小/100%”，不依赖看图软件解释 DPI。
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np

from scope.marker_tool import FAMILIES, family_info, generate_marker

FONT = cv2.FONT_HERSHEY_SIMPLEX
A4_LANDSCAPE_MM = (297.0, 210.0)
A4_PORTRAIT_MM = (210.0, 297.0)


# ------------------------------------------------------------------ 基础绘制
def _px_per_mm(dpi: int) -> float:
    return float(dpi) / 25.4


def _to_px(point_mm, s: float):
    return (int(round(point_mm[0] * s)), int(round(point_mm[1] * s)))


def _text(canvas, text, x_mm, y_mm, size_mm, color, s,
          max_width_mm=None):
    scale = max(0.3, size_mm * s / 24.0)
    if max_width_mm:
        (tw, _), _ = cv2.getTextSize(text, FONT, scale, 1)
        max_px = max_width_mm * s
        if tw > max_px and tw > 1:
            scale *= max_px / tw
    cv2.putText(canvas, text, _to_px((x_mm, y_mm), s), FONT, scale,
                color, 1, cv2.LINE_AA)


def _dashed_line(canvas, start_mm, end_mm, s, color, thickness=1):
    x0, y0 = start_mm
    x1, y1 = end_mm
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx / length, dy / length
    dash, gap = 2.0, 1.5
    t = 0.0
    while t < length:
        t2 = min(t + dash, length)
        cv2.line(canvas,
                 _to_px((x0 + ux * t, y0 + uy * t), s),
                 _to_px((x0 + ux * t2, y0 + uy * t2), s),
                 color, thickness)
        t = t2 + gap


def _marker_with_quiet(family: str, marker_id: int, edge_px: int,
                       quiet_px: int):
    marker = generate_marker(family, marker_id, edge_px)
    total = edge_px + quiet_px * 2
    canvas = np.full((total, total), 255, np.uint8)
    canvas[quiet_px:quiet_px + edge_px,
           quiet_px:quiet_px + edge_px] = marker
    return canvas


def _draw_marker(canvas, family, marker_id, edge_mm, quiet_mm,
                 center_mm, s, angle_deg=0.0):
    edge_px = max(12, int(round(edge_mm * s)))
    quiet_px = max(4, int(round(quiet_mm * s)))
    total = edge_px + quiet_px * 2
    with_quiet = _marker_with_quiet(family, marker_id, edge_px, quiet_px)
    h, w = canvas.shape[:2]
    cx = int(round(center_mm[0] * s))
    cy = int(round(center_mm[1] * s))
    if abs(angle_deg) < 1e-6:
        x0 = int(round(center_mm[0] * s - total / 2.0))
        y0 = int(round(center_mm[1] * s - total / 2.0))
        x1 = max(0, min(w, x0 + total))
        y1 = max(0, min(h, y0 + total))
        sx0 = max(0, -x0)
        sy0 = max(0, -y0)
        canvas[y1 - (y1 - y0):y1, x0:x1] = \
            with_quiet[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
        return
    # 旋转版本：和 C# 一样先放到 1.5 倍画布，再按目标中心平移旋转
    big = int(math.ceil(total * 1.5))
    source = np.full((big, big), 255, np.uint8)
    mask_src = np.zeros((big, big), np.uint8)
    off = (big - total) // 2
    source[off:off + total, off:off + total] = with_quiet
    mask_src[off:off + total, off:off + total] = 255
    mat = cv2.getRotationMatrix2D((big / 2.0, big / 2.0), angle_deg, 1.0)
    mat[0, 2] += cx - big / 2.0
    mat[1, 2] += cy - big / 2.0
    layer = cv2.warpAffine(source, mat, (w, h), flags=cv2.INTER_LINEAR,
                           borderValue=0)
    mask = cv2.warpAffine(mask_src, mat, (w, h),
                          flags=cv2.INTER_NEAREST, borderValue=0)
    canvas[mask > 0] = layer[mask > 0]


# ------------------------------------------------------------------ 竖直侧带
def create_side_band_sheet(family: str = "aruco4x4_50",
                           circumference_mm: float = 204.0,
                           band_height_mm: float = 30.0,
                           edge_mm: float = 20.0,
                           marker_count: int = 6,
                           start_id: int = 7,
                           dpi: int = 300) -> np.ndarray:
    fam = family_info(family)
    if not (math.isfinite(circumference_mm) and 20 < circumference_mm <= 280):
        raise ValueError("工具身周长必须是 20~280 mm 的实测值。")
    if not (math.isfinite(band_height_mm) and 10 < band_height_mm <= 120):
        raise ValueError("侧带高度必须是 10~120 mm。")
    if not (math.isfinite(edge_mm) and 1 < edge_mm <= 100):
        raise ValueError("侧码边长必须是 1~100 mm。")
    if not (1 <= int(marker_count) <= 12):
        raise ValueError("侧码数量必须是 1~12。")
    start_id = int(start_id)
    marker_count = int(marker_count)
    if start_id < 0 or start_id + marker_count - 1 > int(fam["max_id"]):
        raise ValueError(
            f"侧码 ID 超出范围：{start_id}~{start_id + marker_count - 1}，"
            f"{fam['dictionary']} 最大 ID 是 {fam['max_id']}。")
    quiet_mm = max(2.0, edge_mm / 8.0)
    pitch = circumference_mm / marker_count
    required = edge_mm + quiet_mm * 2.0 + 2.0
    if pitch < required:
        raise ValueError(
            f"周长 {circumference_mm:.1f} mm 分 {marker_count} 个码，"
            f"节距只有 {pitch:.1f} mm；当前 {edge_mm:.1f} mm 码加白边"
            f"至少需要 {required:.1f} mm。请增加周长/减少码数，或减小边长。")
    if band_height_mm < required:
        raise ValueError(
            f"侧带高度 {band_height_mm:.1f} mm 不够：{edge_mm:.1f} mm 码 + "
            f"白边 + 裁切余量至少需要 {required:.1f} mm。")
    dpi = int(np.clip(dpi, 72, 1200))
    s = _px_per_mm(dpi)
    width = int(round(A4_LANDSCAPE_MM[0] * s))
    height = int(round(A4_LANDSCAPE_MM[1] * s))
    strip_left = 10.0
    strip_right = strip_left + circumference_mm
    if strip_right > A4_LANDSCAPE_MM[0] - 10.0:
        raise ValueError(
            f"周长 {circumference_mm:.1f} mm 加左右边距超过 A4 横向可打印宽度。"
            "请把侧带分成两段打印，或减小周长/边距。")
    center_y = 95.0
    top_y = center_y - band_height_mm / 2.0
    bottom_y = center_y + band_height_mm / 2.0
    if top_y < 18.0 or bottom_y > 135.0:
        raise ValueError("侧带高度过大，A4 横向放不下；请减小侧带高度。")

    canvas = np.full((height, width), 255, np.uint8)
    for a, b in (((strip_left, top_y), (strip_right, top_y)),
                 ((strip_left, bottom_y), (strip_right, bottom_y)),
                 ((strip_left, top_y), (strip_left, bottom_y)),
                 ((strip_right, top_y), (strip_right, bottom_y))):
        _dashed_line(canvas, a, b, s, 120, 1)
    for i in range(1, marker_count):
        seam_x = strip_left + pitch * i
        _dashed_line(canvas, (seam_x, top_y + 2.0),
                     (seam_x, bottom_y - 2.0), s, 200, 1)
    for i in range(marker_count):
        mid = start_id + i
        center_x = strip_left + pitch * (i + 0.5)
        _draw_marker(canvas, family, mid, edge_mm, quiet_mm,
                     (center_x, center_y), s)
        _text(canvas, f"ID {mid}", center_x - edge_mm / 2.0,
              top_y - 4.0, 3.0, 0, s)

    arrow_y = top_y - 10.0
    cv2.arrowedLine(canvas, _to_px((strip_left + 4.0, arrow_y), s),
                    _to_px((strip_right - 4.0, arrow_y), s), 0, 1,
                    cv2.LINE_AA, 0, 0.02)
    _text(canvas, "wrap around tool body", strip_left, arrow_y - 4.0,
          3.2, 0, s)

    ruler_x, ruler_y = 16.0, 158.0
    for mm in range(0, 51, 5):
        tick = 4.0 if mm % 10 == 0 else 2.5
        cv2.line(canvas, _to_px((ruler_x + mm, ruler_y), s),
                 _to_px((ruler_x + mm, ruler_y + tick), s), 0, 1)
    _text(canvas, "50 mm check ruler", ruler_x + 56.0, ruler_y + 2.0,
          3.2, 0, s)
    _text(canvas,
          "Print 100% / actual size. Top edge of each marker points to tool +Z.",
          14.0, 176.0, 3.3, 0, s)
    _text(canvas,
          "Butt the strip ends at the back and tape; do not stretch or overlap markers.",
          14.0, 183.0, 3.3, 0, s)
    _text(canvas,
          f"circumference {circumference_mm:.1f} mm - {marker_count} markers - "
          f"edge {edge_mm:.1f} mm - IDs {start_id}-{start_id + marker_count - 1}",
          14.0, 190.0, 3.3, 0, s)
    return canvas


def side_band_instructions(family: str, circumference_mm: float,
                           band_height_mm: float, edge_mm: float,
                           marker_count: int, start_id: int,
                           dpi: int) -> str:
    fam = family_info(family)
    return (
        f"{fam['display']} 竖直侧带（A4 横向）\n"
        f"页面：A4 横向 297×210 mm，{int(dpi)} DPI，打印必须选 100%（不要适应页面）。\n"
        f"工具身周长：{circumference_mm:.2f} mm（软尺实测；这是侧带长度，不是直径）\n"
        f"侧带高度：{band_height_mm:.2f} mm\n"
        f"侧码：ID {start_id}~{start_id + marker_count - 1}，边长 {edge_mm:.2f} mm，"
        f"共 {marker_count} 个\n"
        f"节距：{circumference_mm / marker_count:.2f} mm\n\n"
        "使用步骤：\n"
        "1. 先量 50 mm 校验尺；不是 50.0 mm 就按比例修正打印或 Board 的边长。\n"
        "2. 沿虚线裁成一条侧带；每个码的“上边缘”朝工具 +Z（朝向顶码/机身顶部）。\n"
        "3. 绕工具身一圈，接缝放在背面，两端对接后用胶带固定；不要拉伸或重叠。\n"
        "4. 量每个黑边的实际边长、侧带中心到尖端的 z、以及工具轴到标记面的半径 r。\n\n"
        "Board 标定参考（侧面竖直码 β=0，φ=0）：\n"
        f"  ID {start_id}~{start_id + marker_count - 1}: edge={edge_mm:.2f}, "
        "r=实测, z=侧带中心距尖端, θ=等分, β=0, φ=0\n"
        "  圆身：r = 周长 / (2π)\n"
        "  正六棱身：r = 对边 / 2（标记贴在平面上）\n"
        "  顶码保持 ID 0：edge=23.00, r=0, z=顶面距尖端, θ=0, β=90, φ=0\n\n"
        "注意：如果旧 45° 帽的侧码 ID 1~6 还在，本侧带默认用 7~12，"
        "避免和旧码 ID 冲突；也可以在 Board 标定里删除旧 1~6 后再用 1~6。\n"
    )


# ------------------------------------------------------------------ 六棱台帽
def create_crown_sheet(family: str = "aruco4x4_50",
                       bottom_across_flats_mm: float = 65.5,
                       top_across_flats_mm: float = 40.0,
                       bevel_edge_mm: float = 12.0,
                       top_edge_mm: float = 23.0,
                       bevel_start_id: int = 1,
                       top_id: int = 0,
                       dpi: int = 300,
                       facet_angle_deg: float = 45.0,
                       copies_per_page: int = 1) -> np.ndarray:
    if int(copies_per_page) not in (1, 2):
        raise ValueError("每页数量只能是 1 或 2。")
    if int(copies_per_page) == 2:
        return _create_crown_two_up(
            family, bottom_across_flats_mm, top_across_flats_mm,
            bevel_edge_mm, top_edge_mm, bevel_start_id, top_id, dpi,
            facet_angle_deg)
    fam = family_info(family)
    if not (math.isfinite(bottom_across_flats_mm)
            and bottom_across_flats_mm > 0
            and math.isfinite(top_across_flats_mm)
            and top_across_flats_mm > 0):
        raise ValueError("底口/顶面对边必须是大于 0 的数值。")
    if bottom_across_flats_mm <= top_across_flats_mm:
        raise ValueError("底口对边必须大于顶面对边（斜面向上收口）。")
    if not (math.isfinite(facet_angle_deg)
            and 10.0 <= facet_angle_deg <= 75.0):
        raise ValueError("斜面角 β 必须在 10~75° 之间。")
    if not (bevel_edge_mm > 0 and top_edge_mm > 0):
        raise ValueError("标记边长必须大于 0。")
    if bevel_start_id < 0 or bevel_start_id + 5 > int(fam["max_id"]):
        raise ValueError(f"斜面标记 ID 超出范围（0~{fam['max_id']}）。")
    if top_id < 0 or top_id > int(fam["max_id"]):
        raise ValueError(f"顶码 ID 超出范围（0~{fam['max_id']}）。")
    if bevel_start_id <= top_id <= bevel_start_id + 5:
        raise ValueError("顶码 ID 不能和斜面标记 ID 重复。")

    r0 = bottom_across_flats_mm / 2.0
    r1 = top_across_flats_mm / 2.0
    radial_run = r0 - r1
    beta = math.radians(facet_angle_deg)
    slant_height = radial_run * math.tan(beta)   # 轴向高度 h
    slant_length = radial_run / math.cos(beta)   # 展开图径向斜高
    bottom_side = 2.0 * r0 * math.tan(math.pi / 6.0)
    top_side = 2.0 * r1 * math.tan(math.pi / 6.0)

    bevel_quiet = max(2.0, bevel_edge_mm / 8.0)
    bevel_block = bevel_edge_mm + bevel_quiet * 2.0
    if bevel_block > slant_length - 1.0:
        raise ValueError(
            f"斜面标记太大：{bevel_edge_mm:.1f} mm 标记 + 白边需要 "
            f"{bevel_block:.1f} mm，斜面斜高只有 {slant_length:.1f} mm。"
            "请减小斜面标记，或增加顶/底对边差（斜面更高）。")
    top_quiet = max(2.0, top_edge_mm / 10.0)
    if top_edge_mm / math.sqrt(2.0) > r1:
        raise ValueError(
            f"顶码太大：{top_edge_mm:.1f} mm 方码的对角半径超过顶面"
            f"内切圆半径 {r1:.1f} mm。")

    dpi = int(np.clip(dpi, 72, 1200))
    s = _px_per_mm(dpi)
    width = int(round(A4_PORTRAIT_MM[0] * s))
    height = int(round(A4_PORTRAIT_MM[1] * s))
    canvas = np.full((height, width), 255, np.uint8)

    center = (105.0, 128.0)
    vertices = []
    for i in range(6):
        angle = i * math.pi / 3.0
        vertices.append((center[0] + top_side * math.cos(angle),
                         center[1] + top_side * math.sin(angle)))
    bottom_a, bottom_b, normals, midpoints = [], [], [], []
    for i in range(6):
        a, b = vertices[i], vertices[(i + 1) % 6]
        mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        tangent = (dx / length, dy / length)
        normal = (tangent[1], -tangent[0])
        if (normal[0] * (mid[0] - center[0])
                + normal[1] * (mid[1] - center[1])) < 0:
            normal = (-normal[0], -normal[1])
        midpoints.append(mid)
        normals.append(normal)
        bottom_a.append((mid[0] + normal[0] * slant_length
                         - tangent[0] * bottom_side / 2.0,
                         mid[1] + normal[1] * slant_length
                         - tangent[1] * bottom_side / 2.0))
        bottom_b.append((mid[0] + normal[0] * slant_length
                         + tangent[0] * bottom_side / 2.0,
                         mid[1] + normal[1] * slant_length
                         + tangent[1] * bottom_side / 2.0))

    _text(canvas,
          f"{fam['display']} - {facet_angle_deg:g}-degree six-facet "
          "crown sheet - A4 210x297 mm",
          14.0, 16.0, 3.4, 0, s, max_width_mm=182.0)
    _text(canvas,
          f"print 100% / {dpi} DPI - bottom {bottom_across_flats_mm:.1f} / "
          f"top {top_across_flats_mm:.1f} mm - bevel {bevel_edge_mm:.1f} mm - "
          f"top {top_edge_mm:.1f} mm - bevel IDs {bevel_start_id}-"
          f"{bevel_start_id + 5}, top ID {top_id}",
          14.0, 23.0, 2.9, 70, s, max_width_mm=182.0)

    outline = []
    for i in range(6):
        outline.extend([vertices[i], bottom_a[i], bottom_b[i]])
    pts = np.asarray([_to_px(p, s) for p in outline], np.int32)
    cv2.polylines(canvas, [pts], True, 0, 2, cv2.LINE_AA)
    for i in range(6):
        _dashed_line(canvas, vertices[i], vertices[(i + 1) % 6],
                     s, 120, 1)

    for i in range(6):
        marker_center = (midpoints[i][0] + normals[i][0] * slant_length / 2.0,
                         midpoints[i][1] + normals[i][1] * slant_length / 2.0)
        up = (-normals[i][0], -normals[i][1])
        angle = math.degrees(math.atan2(-up[0], -up[1]))
        id_index = (6 - i) % 6
        _draw_marker(canvas, family, bevel_start_id + id_index,
                     bevel_edge_mm, bevel_quiet, marker_center, s, angle)

    top_angle = math.degrees(math.atan2(normals[0][0], normals[0][1]))
    _draw_marker(canvas, family, top_id, top_edge_mm, top_quiet,
                 center, s, top_angle)

    for i in range(6):
        a, b = vertices[i], vertices[(i + 1) % 6]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        tangent = (dx / length, dy / length)
        label = (midpoints[i][0] + normals[i][0] * (slant_length - 2.5)
                 + tangent[0] * (bottom_side / 2.0 - 5.0),
                 midpoints[i][1] + normals[i][1] * (slant_length - 2.5)
                 + tangent[1] * (bottom_side / 2.0 - 5.0))
        id_index = (6 - i) % 6
        _text(canvas, str(bevel_start_id + id_index), label[0] - 1.5,
              label[1] + 1.2, 2.6, 90, s)

    arrow_start = (midpoints[0][0] + normals[0][0] * (slant_length + 1.0),
                   midpoints[0][1] + normals[0][1] * (slant_length + 1.0))
    arrow_end = (midpoints[0][0] + normals[0][0] * (slant_length + 8.0),
                 midpoints[0][1] + normals[0][1] * (slant_length + 8.0))
    cv2.arrowedLine(canvas, _to_px(arrow_start, s), _to_px(arrow_end, s),
                    0, 2, cv2.LINE_AA, 0, 0.2)
    _text(canvas, f"ID {bevel_start_id} / +X", arrow_end[0] - 4.0,
          arrow_end[1] + 4.0, 2.8, 0, s)

    notes = [
        "Cut: solid outline + bottom edges. Fold: dashed hexagon edges "
        f"({facet_angle_deg:g} deg).",
        "Trapezoid slant edges are seams: bring them together and tape/glue inside.",
        f"Bevel marker top edge points to the top face; top marker bottom edge points to ID {bevel_start_id}",
        "Fold the six trapezoids down/out; the bottom hexagon opening should sit on the cylinder end.",
        "After printing: verify the 50 mm ruler, then measure the real black border and marker-face R/z.",
        "Board values (paper surface): bevel r = (bottom+top)/2, "
        f"beta = {facet_angle_deg:g} deg; top r = 0, beta = 90 deg.",
    ]
    note_y = 182.0
    for note in notes:
        _text(canvas, note, 14.0, note_y, 2.9, 0, s, max_width_mm=182.0)
        note_y += 6.0

    ruler_x, ruler_y = 14.0, 268.0
    cv2.line(canvas, _to_px((ruler_x, ruler_y), s),
             _to_px((ruler_x + 50.0, ruler_y), s), 0, 2)
    for mm in range(0, 51, 5):
        tick = (4.0 if mm % 10 == 0 else 2.5) * s
        x = _to_px((ruler_x + mm, ruler_y), s)[0]
        y = _to_px((ruler_x, ruler_y), s)[1]
        cv2.line(canvas, (x, int(round(y - tick))),
                 (x, int(round(y + tick))), 0, 1)
    _text(canvas, "50 mm check ruler", 68.0, ruler_y + 2.0, 3.0, 0, s)
    _text(canvas,
          f"bevel center: z = bottom edge + {slant_height / 2.0:.2f} mm, "
          f"r = {(r0 + r1) / 2.0:.2f} mm; "
          f"top face: z = bottom edge + {slant_height:.2f} mm",
          14.0, 278.0, 2.7, 70, s, max_width_mm=182.0)
    return canvas


def _create_crown_two_up(family: str, bottom_across_flats_mm: float,
                         top_across_flats_mm: float, bevel_edge_mm: float,
                         top_edge_mm: float, bevel_start_id: int,
                         top_id: int, dpi: int,
                         facet_angle_deg: float) -> np.ndarray:
    """A4 竖版双联：裁出单网展开图，上下叠两个，只保留标题/50mm 尺/一行提示。"""
    fam = family_info(family)
    r0 = bottom_across_flats_mm / 2.0
    r1 = top_across_flats_mm / 2.0
    beta = math.radians(facet_angle_deg)
    if (r0 <= r1 or not (10.0 <= facet_angle_deg <= 75.0)):
        raise ValueError("双联排版需要有效底口/顶面和斜面角。")
    slant_length = (r0 - r1) / math.cos(beta)
    bottom_side = 2.0 * r0 * math.tan(math.pi / 6.0)
    outer_radius = math.hypot(r1 + slant_length, bottom_side / 2.0)
    crop_half = outer_radius + 2.0
    # 横向多留 12mm，避免右侧“ID n / +X”箭头文字被裁掉；纵向保持紧凑才放得下双联。
    crop_x_half = crop_half + 12.0
    crop_size = crop_half * 2.0

    first_top = 28.0
    gap = 6.0
    second_top = first_top + crop_size + gap
    bottom_needed = second_top + crop_size + 42.0
    if bottom_needed > 297.0:
        raise ValueError(
            f"当前斜面角/尺寸的双联展开图放不进 A4：需要 "
            f"{bottom_needed:.0f} mm 高度。请减小斜面角/底口/顶面对边，"
            "或改回每页 1 个。")

    dpi = int(np.clip(dpi, 72, 1200))
    s = _px_per_mm(dpi)
    width = int(round(A4_PORTRAIT_MM[0] * s))
    height = int(round(A4_PORTRAIT_MM[1] * s))
    canvas = np.full((height, width), 255, np.uint8)

    single = create_crown_sheet(
        family, bottom_across_flats_mm, top_across_flats_mm,
        bevel_edge_mm, top_edge_mm, bevel_start_id, top_id, dpi,
        facet_angle_deg, copies_per_page=1)
    x0 = int(round((105.0 - crop_x_half) * s))
    y0 = int(round((128.0 - crop_half) * s))
    size_x = int(round(crop_x_half * 2.0 * s))
    size_y = int(round(crop_size * s))
    if x0 < 0 or y0 < 0 or x0 + size_x > single.shape[1]             or y0 + size_y > single.shape[0]:
        raise ValueError("双联裁剪区域超出单页图纸。")
    crop = single[y0:y0 + size_y, x0:x0 + size_x]
    for top_mm in (first_top, second_top):
        dy = int(round(top_mm * s))
        canvas[dy:dy + size_y, x0:x0 + size_x] = crop

    _text(canvas,
          f"{fam['display']} - {facet_angle_deg:g}-degree crown - two-up - "
          "A4 210x297 mm",
          14.0, 16.0, 3.4, 0, s, max_width_mm=182.0)

    ruler_x = 16.0
    ruler_y = second_top + crop_size + 14.0
    cv2.line(canvas, (int(round(ruler_x * s)), int(round(ruler_y * s))),
             (int(round((ruler_x + 50.0) * s)), int(round(ruler_y * s))),
             0, 2)
    for mm in range(0, 51, 5):
        tick = 4.0 if mm % 10 == 0 else 2.5
        x = int(round((ruler_x + mm) * s))
        y0t = int(round(ruler_y * s))
        y1t = int(round((ruler_y + tick) * s))
        cv2.line(canvas, (x, y0t), (x, y1t), 0, 1)
    _text(canvas, "50 mm check ruler", ruler_x + 56.0, ruler_y + 2.0,
          3.2, 0, s)
    _text(canvas,
          "Print 100% / actual size. Fold and Board values: see the .txt file.",
          14.0, ruler_y + 14.0, 3.2, 0, s, max_width_mm=182.0)
    return canvas


def crown_instructions(family: str, bottom_across_flats_mm: float,
                       top_across_flats_mm: float, bevel_edge_mm: float,
                       top_edge_mm: float, bevel_start_id: int,
                       top_id: int, dpi: int,
                       facet_angle_deg: float = 45.0) -> str:
    fam = family_info(family)
    r0 = bottom_across_flats_mm / 2.0
    r1 = top_across_flats_mm / 2.0
    beta = math.radians(facet_angle_deg)
    h = (r0 - r1) * math.tan(beta)
    slant = (r0 - r1) / math.cos(beta)
    lines = [
        f"{fam['display']} {facet_angle_deg:g}° 六棱台帽展开图",
        f"字典：{fam['dictionary']}，可用 ID 0~{fam['max_id']}",
        f"页面：A4 210×297 mm，{int(dpi)} DPI，打印必须选 100%（不要适应页面）。",
        "",
        f"底口对边：{bottom_across_flats_mm:.2f} mm（内半径 r0={r0:.2f}）",
        f"顶面对边：{top_across_flats_mm:.2f} mm（内半径 r1={r1:.2f}）",
        f"斜面：{facet_angle_deg:g}°，竖直高度 h={h:.2f} mm，"
        f"斜高 S={slant:.2f} mm",
        f"斜面标记：ID {bevel_start_id}~{bevel_start_id + 5}，"
        f"边长 {bevel_edge_mm:.2f} mm",
        f"顶面标记：ID {top_id}，边长 {top_edge_mm:.2f} mm",
        "",
        "折叠说明：",
        "1. 沿实线裁剪外轮廓；中央六边形的 6 条边是折线（图中虚线）。",
        f"2. 打印面朝外，把 6 个梯形向下折 {facet_angle_deg:g}°；"
        "相邻梯形的斜边是接缝，"
        "对齐后在纸内侧贴胶带/涂胶。",
        "3. 折好后底口内对边应约为底口对边尺寸，可扣在圆柱端部。",
        "4. 帽子的底边要固定在一个已知 z 平面（杯口/台阶），不能上下滑；"
        "否则 z 会变。",
        f"5. 图中箭头处是 ID {bevel_start_id}（工具 +X）；其余 ID 从箭头处"
        "逆时针（俯视）依次递增。",
        f"6. 顶码的下边缘朝 ID {bevel_start_id}；斜面码的上边缘朝顶面。",
        "",
        "Board 标定参考（以帽子底边为 z 起点）：",
        f"  顶码 ID {top_id}: r=0, z=底边+{h:.2f} mm, θ=0, "
        "法线倾角=90°(β=90), φ=0",
    ]
    for i in range(6):
        lines.append(
            f"  斜面 ID {bevel_start_id + i}: r={(r0 + r1) / 2.0:.2f} mm, "
            f"z=底边+{h / 2.0:.2f} mm, θ={i * 60}, "
            f"法线倾角={90.0 - facet_angle_deg:g}°(斜面角 β={facet_angle_deg:g}), "
            "φ=0")
    lines += [
        "",
        "注意：",
        "- 实际 r/z 受纸张厚度、折线误差、安装高度影响，务必用卡尺实测后"
        "填入 Board。",
        "- 如果 Board 的联合残差很大，先试“θ 取反”；斜面标记的 θ 方向"
        "容易填反。",
        f"- 斜面标记在 {facet_angle_deg:g}° 视角下会被压缩，"
        "相机要靠近或提高分辨率，"
        "保证每个标记 ≥40 px。",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------ PDF
def save_pdf_a4(path: str, image: np.ndarray, landscape: bool,
                dpi: int = 300) -> str:
    """把 A4 图纸写成单页 PDF（页面框 A4，打印选 100%）。"""
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    try:
        from PIL import Image
    except ImportError as exc:                        # noqa: BLE001
        raise RuntimeError("生成 PDF 需要 Pillow：pip install Pillow") from exc
    img = Image.fromarray(image) if image.ndim == 2 else \
        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    # 页面尺寸由像素数/DPI 推出；图纸本身按 A4 尺寸生成，所以页面就是 A4。
    img.save(path, "PDF", resolution=float(dpi))
    return path

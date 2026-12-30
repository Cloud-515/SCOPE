#!/usr/bin/env python
"""生成环绕 Board 的 toolboard.json（与 C# 版格式完全一致）。

正式使用前必须按实测重填：圆柱半径、标记中心高度 z、标定边长、θ/φ。

用法:
    # 6 个 12mm 标记，半径 20mm，标记中心离底部 100mm
    python tools/gen_tool_board.py --out config/tools/driver_board.json \
        --count 6 --radius-mm 20 --z-mm 100 --edge-mm 12

    # 改成单个大标记（不适合环绕 Board，仅用于单标记模式）
    python tools/gen_tool_board.py --count 1 --radius-mm 20 --z-mm 100 --edge-mm 40
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scope.marker_tool import (  # noqa: E402
    CROWN_PRESET_ORDER, CROWN_PRESETS, FAMILIES, ToolBoard,
    ToolBoardMarker, build_board, crown_board_file, family_info,
    generate_board_marker, validate_board,
)


def build_crown_board(family: str, bottom_across_flats_mm: float,
                      top_across_flats_mm: float, facet_angle_deg: float,
                      bevel_edge_mm: float, top_edge_mm: float,
                      bevel_start_id: int, top_id: int) -> ToolBoard:
    """按六棱台帽展开图参数生成 Board（以帽底边为 z 起点）。"""
    fam = family_info(family)
    if bottom_across_flats_mm <= top_across_flats_mm:
        raise ValueError("底口对边必须大于顶面对边")
    if not (10.0 <= facet_angle_deg <= 75.0):
        raise ValueError("斜面角 β 必须在 10~75° 之间")
    if bevel_start_id < 0 or bevel_start_id + 5 > int(fam["max_id"]):
        raise ValueError(f"斜面标记 ID 超出范围（0~{fam['max_id']}）")
    if top_id < 0 or top_id > int(fam["max_id"]):
        raise ValueError(f"顶码 ID 超出范围（0~{fam['max_id']}）")
    if bevel_start_id <= top_id <= bevel_start_id + 5:
        raise ValueError("顶码 ID 不能和斜面标记 ID 重复")

    r0 = bottom_across_flats_mm / 2.0
    r1 = top_across_flats_mm / 2.0
    beta = math.radians(facet_angle_deg)
    height = (r0 - r1) * math.tan(beta)
    radius = (r0 + r1) / 2.0
    # facet_angle_deg 是斜面与水平面的夹角；generate_board_marker 的
    # normal_tilt_deg 是标记法线相对水平面的倾角，二者互余（45° 时相等）。
    normal_tilt = 90.0 - facet_angle_deg
    markers = []
    for i in range(6):
        data = generate_board_marker(
            bevel_start_id + i, bevel_edge_mm, radius, height / 2.0,
            i * 60.0, 0.0, normal_tilt)
        markers.append(ToolBoardMarker(
            id=int(data["id"]), edge_mm=float(bevel_edge_mm),
            azimuth_deg=float(data["azimuthDeg"]), in_plane_deg=0.0,
            center_mm=tuple(data["centerToolMm"]),
            corners_mm=np.asarray(data["corners"], np.float32)))
    top = generate_board_marker(
        top_id, top_edge_mm, 0.0, height, 0.0, 0.0, 90.0)
    markers.append(ToolBoardMarker(
        id=int(top["id"]), edge_mm=float(top_edge_mm),
        azimuth_deg=0.0, in_plane_deg=0.0,
        center_mm=tuple(top["centerToolMm"]),
        corners_mm=np.asarray(top["corners"], np.float32)))
    markers.sort(key=lambda m: int(m.id))
    board = ToolBoard(name="六棱台帽标记 Board", dictionary=fam["dictionary"],
                      radius_mm=radius, markers=markers)
    issues = validate_board(board)
    errors = [msg for sev, _mid, msg in issues if sev == "error"]
    if errors:
        raise ValueError("Board 几何校验失败：" + " ".join(errors))
    board.warnings = [msg for sev, _mid, msg in issues if sev == "warning"]
    return board


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 toolboard.json")
    ap.add_argument("--out", default=None,
                    help="输出路径（默认环形 Board 用 driver_board.json，"
                         "帽用 driver_crown_board.json）")
    ap.add_argument("--family", default="aruco4x4_50", choices=list(FAMILIES))
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--radius-mm", type=float, default=None,
                    help="圆柱半径（贴背板时 = R + 背板厚度）")
    ap.add_argument("--z-mm", type=float, default=None,
                    help="标记中心到工具底部中心的轴向距离")
    ap.add_argument("--edge-mm", type=float, default=12.0,
                    help="标记黑色边框外沿边长，以卡尺实测为准")
    ap.add_argument("--phi-deg", type=float, default=0.0,
                    help="面内旋转（标记上边缘朝工具顶部时为 0°）")
    ap.add_argument("--normal-tilt-deg", type=float, default=0.0,
                    help="法线倾角：0=圆柱侧面，90=顶面，45=斜面")
    ap.add_argument("--name", default="工具环绕标记 Board")
    # ---- 六棱台帽（与 gen_markers --mode crown 的参数对应） ----
    ap.add_argument("--crown", action="store_true",
                    help="按六棱台帽生成 Board：6 个斜面 + 1 个顶码")
    ap.add_argument("--crown-preset", choices=list(CROWN_PRESET_ORDER),
                    default=None,
                    help="按内置六棱台帽版本一键生成（45/52/60），"
                         "默认输出到该版本约定的 Board 路径；"
                         "显式传入的几何参数优先")
    ap.add_argument("--bottom-across-flats-mm", type=float, default=None,
                    help="帽底口对边（默认 65.5）")
    ap.add_argument("--top-across-flats-mm", type=float, default=None,
                    help="帽顶面对边（默认 40）")
    ap.add_argument("--facet-angle-deg", type=float, default=None,
                    help="斜面与水平面的夹角 β（10~75°，默认 45）；"
                         "标记法线倾角自动取 90°-β")
    ap.add_argument("--bevel-edge-mm", type=float, default=None,
                    help="斜面标记实测边长（默认 12）")
    ap.add_argument("--top-edge-mm", type=float, default=None,
                    help="顶码实测边长（默认 23）")
    ap.add_argument("--bevel-start-id", type=int, default=None,
                    help="斜面起始 ID（默认 1）")
    ap.add_argument("--top-id", type=int, default=None,
                    help="顶码 ID（默认 0）")
    args = ap.parse_args()

    preset = CROWN_PRESETS.get(args.crown_preset) if args.crown_preset else None
    if preset is not None:
        args.crown = True

    def _pick(value, key, fallback):
        if value is not None:
            return value
        if preset is not None:
            return preset[key]
        return fallback

    if args.crown:
        board = build_crown_board(
            args.family,
            float(_pick(args.bottom_across_flats_mm,
                        "bottom_across_flats_mm", 65.5)),
            float(_pick(args.top_across_flats_mm,
                        "top_across_flats_mm", 40.0)),
            float(_pick(args.facet_angle_deg, "facet_angle_deg", 45.0)),
            float(_pick(args.bevel_edge_mm, "bevel_edge_mm", 12.0)),
            float(_pick(args.top_edge_mm, "top_edge_mm", 23.0)),
            int(_pick(args.bevel_start_id, "bevel_start_id", 1)),
            int(_pick(args.top_id, "top_id", 0)))
        if args.name != "工具环绕标记 Board":
            board.name = str(args.name)
        elif preset is not None:
            board.name = (f"六棱台帽标记 Board ({preset['label']}, "
                          f"{args.family})")
        else:
            board.name = "六棱台帽标记 Board"
    else:
        if args.radius_mm is None or args.z_mm is None:
            print("环形 Board 必须给 --radius-mm 和 --z-mm（或用 --crown）")
            return 2
        board = build_board(args.count, args.radius_mm, args.z_mm,
                            args.edge_mm, args.family, args.phi_deg,
                            args.normal_tilt_deg)
        board.name = str(args.name)
    default_out = ("config/tools/driver_crown_board.json" if args.crown
                   else "config/tools/driver_board.json")
    if preset is not None:
        default_out = (crown_board_file(args.crown_preset, args.family)
                       or preset["board_file"])
    path = board.save(args.out or default_out)
    print(f"已生成 {path}")
    print(f"  字典 {board.dictionary}，{len(board.markers)} 个标记，"
          f"半径 {board.radius_mm:g}mm")
    print("  标记清单：")
    for m in board.markers:
        print(f"    ID {m.id}: θ={m.azimuth_deg:g}° z={m.center_mm[2]:g}mm "
              f"边长 {m.edge_mm:g}mm")
    print("提醒：")
    print("  1. 这里的半径/z/边长都是占位值，正式使用必须按实测重填后重新生成。")
    print("  2. 打印标记后先用卡尺量 50mm 校验尺，再量每个标记的实际边长。")
    print("  3. θ 的顺/逆时针符号很容易填反：多个标记同时可见但 joint RMS")
    print("     很大时，先试一次 θ 取反（把每个 azimuthDeg 改成 360-θ）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

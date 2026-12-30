#!/usr/bin/env python
"""六棱台帽 3D 打印件自检：STL 网格 + 贴纸图 + 与 crown Board 的几何一致性。

用法:
    python tools/_test_crown_stl.py
"""
from __future__ import annotations

import math
import os
import struct
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from scope.marker_tool import (  # noqa: E402
    CROWN_PRESET_ORDER, CROWN_PRESETS, FAMILIES, ToolBoard,
    crown_board_file, family_info, marker_normal,
)
from gen_crown_stl import (  # noqa: E402
    build_crown_mesh, compute_crown_layout, create_crown_sticker_sheet,
    crown_stl_instructions, main as crown_main, write_binary_stl,
)
from gen_tool_board import build_crown_board  # noqa: E402

FAILS: list = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def detect_ids(image):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary,
                                       cv2.aruco.DetectorParameters())
    _corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return []
    return sorted({int(v) for v in np.asarray(ids).ravel()})


def read_stl(path):
    data = open(path, "rb").read()
    n = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * n:
        raise ValueError("STL 文件长度不对")
    tris = []
    normals = []
    for k in range(n):
        vals = struct.unpack_from("<12fH", data, 84 + 50 * k)
        normals.append(np.asarray(vals[0:3], np.float64))
        tris.append(np.asarray(vals[3:12], np.float64).reshape(3, 3))
    return tris, normals


def has_vertex(vertices, p, tol=1e-3):
    v = np.asarray(vertices, np.float64)
    d = np.linalg.norm(v - np.asarray(p, np.float64)[None, :], axis=1)
    return bool(float(np.min(d)) <= tol)


def stl_volume(tris):
    vol = 0.0
    for t in tris:
        vol += float(np.dot(t[0], np.cross(t[1], t[2]))) / 6.0
    return vol


def test_default(tmp):
    print("\n[1] 45° 默认参数：STL 几何 / 凹槽 / 贴纸 / 说明")
    layout = compute_crown_layout()
    check("斜面静区未被收窄", layout["bevel_quiet_mm"] == 2.0,
          f"{layout['bevel_quiet_mm']}")
    check("凹槽尺寸 16.5 / 28.1",
          abs(layout["recess_bevel_mm"] - 16.5) < 1e-9
          and abs(layout["recess_top_mm"] - 28.1) < 1e-9,
          f"{layout['recess_bevel_mm']:.2f}/{layout['recess_top_mm']:.2f}")
    check("内腔底口对边 59.84", abs(layout["inner_bottom_across_flats_mm"]
                                  - 59.8388) < 0.05,
          f"{layout['inner_bottom_across_flats_mm']:.3f}")

    mesh = build_crown_mesh(layout)
    verts = mesh["vertices"]
    tris = mesh["triangles"]
    check("网格封闭（构建时已校验）", mesh["volume_mm3"] > 0)
    rel = abs(mesh["volume_mm3"] - mesh["volume_expected_mm3"]) \
        / mesh["volume_expected_mm3"]
    check("网格体积 = 理论体积", rel < 1e-4,
          f"{mesh['volume_mm3']:.2f} vs {mesh['volume_expected_mm3']:.2f}")
    # 包围盒：z=0..h；x/y 由外底六边形决定
    zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())
    check("z 范围 0..h", abs(zmin) < 1e-6
          and abs(zmax - layout["height_mm"]) < 1e-4,
          f"{zmin:.4f}..{zmax:.4f}")
    check("x 范围 ±r0", abs(float(verts[:, 0].min()) + layout["r0"]) < 1e-3
          and abs(float(verts[:, 0].max()) - layout["r0"]) < 1e-3,
          f"{verts[:, 0].min():.2f}..{verts[:, 0].max():.2f}")
    check("y 极值 = ±2r0/sqrt3",
          abs(float(verts[:, 1].max()) - 2 * layout["r0"] / math.sqrt(3)) < 1e-3,
          f"{verts[:, 1].max():.2f}")

    # 斜面 0 凹槽：四个上沿 + 四个槽底角点
    r0 = layout["r0"]
    beta = layout["beta_rad"]
    S = layout["slant_mm"]
    depth = layout["recess_depth_mm"]
    b = layout["recess_bevel_mm"]
    O = np.array([r0, 0.0, 0.0])
    t = np.array([0.0, 1.0, 0.0])
    U = np.array([-math.cos(beta), 0.0, math.sin(beta)])
    N = np.array([math.sin(beta), 0.0, math.cos(beta)])

    def P(u, v, off=0.0):
        return O + u * t + v * U - off * N

    ok_rim = all(has_vertex(verts, P(su * b / 2, S / 2 + sv * b / 2))
                 for su in (-1, 1) for sv in (-1, 1))
    ok_floor = all(has_vertex(verts, P(su * b / 2, S / 2 + sv * b / 2, depth))
                   for su in (-1, 1) for sv in (-1, 1))
    check("斜面 0 凹槽上沿/槽底顶点存在", ok_rim and ok_floor)
    at = layout["recess_top_mm"] / 2.0
    h = layout["height_mm"]
    ok_top = all(
        has_vertex(verts, (sx * at, sy * at, h))
        and has_vertex(verts, (sx * at, sy * at, h - depth))
        for sx in (-1, 1) for sy in (-1, 1))
    check("顶面凹槽上沿/槽底顶点存在", ok_top)

    # 所有三角面法向朝外（由有向体积 > 0 与闭合性保证）；检查体积正
    check("有向体积为正（法向朝外）", mesh["volume_mm3"]
          > mesh["volume_expected_mm3"] * 0.999)

    # 写 STL 后读回校验
    stl_path = os.path.join(tmp, "crown.stl")
    write_binary_stl(stl_path, verts, tris, "test")
    stl_tris, normals = read_stl(stl_path)
    check("STL 三角数", len(stl_tris) == len(tris),
          f"{len(stl_tris)} vs {len(tris)}")
    lens = [float(np.linalg.norm(n)) for n in normals]
    check("STL 法向都是单位向量", all(abs(l - 1.0) < 1e-4 for l in lens))
    v_stl = stl_volume(stl_tris)
    check("STL 有向体积与网格一致",
          0 < abs(v_stl - mesh["volume_mm3"]) < 0.1,
          f"{v_stl:.2f} vs {mesh['volume_mm3']:.2f}")

    # 贴纸图（测试用 150 DPI 提速）
    sheet = create_crown_sticker_sheet(layout, dpi=150)
    check("贴纸图 A4 纵向", sheet.shape == (1754, 1240), str(sheet.shape))
    ids = detect_ids(sheet)
    check("贴纸 ID 0~6 各可解码", ids == list(range(7)), str(ids))

    # Board 与 STL 标记面一致（45°）
    board = build_crown_board(
        "aruco4x4_50", layout["bottom_across_flats_mm"],
        layout["top_across_flats_mm"], layout["facet_angle_deg"],
        layout["bevel_edge_mm"], layout["top_edge_mm"],
        layout["bevel_start_id"], layout["top_id"])
    side0 = board.find(1)
    expected_n = np.array([math.sin(beta), 0.0, math.cos(beta)])
    got_n = marker_normal(side0.corners_mm)
    check("45° Board 标记法线 = 物理外法线",
          float(np.linalg.norm(got_n - expected_n)) < 1e-5,
          str(got_n))
    check("Board 侧码中心 = STL 斜面中心",
          abs(side0.center_mm[0] - layout["r_mid"]) < 0.01
          and abs(side0.center_mm[2] - layout["z_mid"]) < 0.01)

    # 贴纸角点都落在凹槽矩形内（斜面 0 的局部坐标）
    # 贴纸黑边由 Board 角点给出，转换到斜面局部 (u,v)
    corners = np.asarray(side0.corners_mm, np.float64)
    uvals = corners @ t
    vvals = (corners - O) @ U
    inside = (np.all(np.abs(uvals) <= b / 2 - 0.2)
              and np.all(np.abs(vvals - S / 2) <= b / 2 - 0.2))
    check("斜面黑边完整落在凹槽内", bool(inside),
          f"u={uvals.min():.2f}..{uvals.max():.2f} "
          f"v={vvals.min():.2f}..{vvals.max():.2f}")

    txt = crown_stl_instructions(layout, stl_path, stl_path + ".png")
    check("说明含内腔/贴纸/Board 命令",
          "内腔底口对边" in txt and "贴纸与凹槽" in txt
          and "gen_tool_board.py --crown" in txt)


def test_60(tmp):
    print("\n[2] 60° + 19mm 侧码：静区自适应 / 网格 / 贴纸")
    layout = compute_crown_layout(facet_angle_deg=60.0, bevel_edge_mm=19.0)
    check("60° 斜面静区自动收窄",
          layout["bevel_quiet_reduced"]
          and 1.0 <= layout["bevel_quiet_mm"] < 2.375,
          f"{layout['bevel_quiet_mm']:.3f}")
    check("60° 顶面静区保持 2.30",
          abs(layout["top_quiet_mm"] - 2.3) < 1e-9)
    check("60° 内腔底口 60.88",
          abs(layout["inner_bottom_across_flats_mm"] - 60.876) < 0.05,
          f"{layout['inner_bottom_across_flats_mm']:.3f}")
    mesh = build_crown_mesh(layout)
    rel = abs(mesh["volume_mm3"] - mesh["volume_expected_mm3"]) \
        / mesh["volume_expected_mm3"]
    check("60° 网格体积 = 理论体积", rel < 1e-4,
          f"{mesh['volume_mm3']:.2f} vs {mesh['volume_expected_mm3']:.2f}")
    sheet = create_crown_sticker_sheet(layout, dpi=150)
    check("60° 贴纸图可解码 ID 0~6", detect_ids(sheet) == list(range(7)))

    # 关键：60° 时 Board 标记法线应为 90-60=30° 倾角（物理斜面）
    board = build_crown_board(
        "aruco4x4_50", layout["bottom_across_flats_mm"],
        layout["top_across_flats_mm"], 60.0, 19.0, 23.0, 1, 0)
    beta = math.radians(60.0)
    for i in range(6):
        m = board.find(1 + i)
        th = math.radians(60.0 * i)
        expected = np.array([math.sin(beta) * math.cos(th),
                             math.sin(beta) * math.sin(th),
                             math.cos(beta)])
        got = marker_normal(m.corners_mm)
        if float(np.linalg.norm(got - expected)) > 1e-5:
            check(f"60° Board ID {1 + i} 法线", False, str(got))
            break
    else:
        check("60° Board 6 个侧码法线 = 物理外法线", True)
    top = board.find(0)
    check("60° Board 顶码法线 = +Z",
          float(np.linalg.norm(marker_normal(top.corners_mm)
                               - np.array([0.0, 0.0, 1.0]))) < 1e-5)
    check("60° Board z 中心 = h/2",
          abs(board.find(1).center_mm[2] - layout["z_mid"]) < 0.01)


def test_board_presets():
    print("\n[2b] 三种内置六棱台帽 Board 预设（45°/52°/60° × 各标记家族）")
    check("内置预设为 45/52/60", tuple(CROWN_PRESET_ORDER) == ("45", "52", "60"))
    for key in CROWN_PRESET_ORDER:
        preset = CROWN_PRESETS[key]
        for fam_key, fam_info in FAMILIES.items():
            rel = crown_board_file(key, fam_key)
            path = os.path.join(ROOT, rel)
            tag = f"{key}°/{fam_key}"
            check(f"{tag} Board 文件存在", bool(rel) and os.path.isfile(path),
                  rel)
            if not path or not os.path.isfile(path):
                continue
            board = ToolBoard.load(path,
                                   expected_dictionary=fam_info["dictionary"])
            built = build_crown_board(
                fam_key, preset["bottom_across_flats_mm"],
                preset["top_across_flats_mm"], preset["facet_angle_deg"],
                preset["bevel_edge_mm"], preset["top_edge_mm"],
                preset["bevel_start_id"], preset["top_id"])
            check(f"{tag} Board 7 个标记（6 斜面 + 1 顶码）",
                  len(board.markers) == 7 and len(built.markers) == 7)
            max_diff = 0.0
            for mid in range(7):
                a, b = board.find(mid), built.find(mid)
                max_diff = max(
                    max_diff,
                    float(np.max(np.abs(
                        np.asarray(a.corners_mm, np.float64)
                        - np.asarray(b.corners_mm, np.float64)))))
            check(f"{tag} Board 坐标与预设几何一致", max_diff < 1e-4,
                  f"max diff {max_diff:.6f} mm")
            check(f"{tag} Board 侧码/顶码边长",
                  abs(board.find(1).edge_mm - preset["bevel_edge_mm"]) < 1e-6
                  and abs(board.find(0).edge_mm - preset["top_edge_mm"]) < 1e-6,
                  f"{board.find(1).edge_mm:g}/{board.find(0).edge_mm:g} mm")


def test_inner_override(tmp):
    print("\n[3] 内腔底口对边反推（配合间隙）/ 命令行写出")
    layout = compute_crown_layout(inner_bottom_across_flats_mm=66.0)
    check("内腔底口对边 = 66.0",
          abs(layout["inner_bottom_across_flats_mm"] - 66.0) < 1e-6,
          f"{layout['inner_bottom_across_flats_mm']:.4f}")
    expected_af0 = 66.0 + 2.0 * 2.0 / math.sin(math.radians(45.0))
    check("外表面底口自动加大",
          abs(layout["bottom_across_flats_mm"] - expected_af0) < 1e-6,
          f"{layout['bottom_across_flats_mm']:.3f}")
    mesh = build_crown_mesh(layout)
    check("反推后网格体积 = 理论体积",
          abs(mesh["volume_mm3"] - mesh["volume_expected_mm3"])
          / mesh["volume_expected_mm3"] < 1e-4)
    txt = crown_stl_instructions(
        layout, os.path.join(tmp, "x.stl"), os.path.join(tmp, "x.png"))
    check("说明提示 Board 需用新底口", "必须用新的外表面底口对边" in txt)

    # 命令行完整写文件
    out_stl = os.path.join(tmp, "cli_crown.stl")
    rc = crown_main([
        "--out", out_stl, "--dpi", "100", "--inner-bottom-across-flats-mm",
        "65.0", "--facet-angle-deg", "60", "--bevel-edge-mm", "19", "--pdf"])
    check("命令行返回 0", rc == 0)
    check("STL 已写出", os.path.exists(out_stl)
          and os.path.getsize(out_stl) > 84)
    base = os.path.splitext(out_stl)[0]
    check("贴纸图/说明/PDF 已写出",
          os.path.exists(base + "_stickers.png")
          and os.path.exists(base + "_stickers.txt")
          and os.path.exists(base + "_stickers.pdf"))


def test_errors():
    print("\n[4] 参数校验")
    cases = [
        ("斜面角 80° 报错", dict(facet_angle_deg=80.0)),
        ("底口不大于顶面报错", dict(top_across_flats_mm=70.0)),
        ("斜面码放不下报错", dict(facet_angle_deg=10.0)),
        ("顶码放不下报错", dict(top_edge_mm=36.0)),
        ("壁厚过大胆报错", dict(wall_mm=15.0)),
        ("凹槽深 ≥ 壁厚报错", dict(recess_depth_mm=2.5)),
        ("内腔反推后底口不大于顶面报错",
         dict(inner_bottom_across_flats_mm=38.0)),
    ]
    for name, kwargs in cases:
        try:
            compute_crown_layout(**kwargs)
            check(name, False)
        except ValueError:
            check(name, True)


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="scope_crown_stl_")
    test_default(tmp)
    test_60(tmp)
    test_board_presets()
    test_inner_override(tmp)
    test_errors()
    print()
    if FAILS:
        print(f"CROWN STL: FAIL ({len(FAILS)} 项)")
        for name in FAILS:
            print(f"  - {name}")
        return 1
    print("CROWN STL: PASS")
    print(f"临时输出 {tmp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

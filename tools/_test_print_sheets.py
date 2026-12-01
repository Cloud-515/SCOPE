#!/usr/bin/env python
"""打印图自检：平板图 / 侧带 / 六棱台帽（β 可调、双联）/ A4 PDF。

验证：
- 平板图 A4 纵向（默认）/ A4 横向 / 紧凑三种版式，ID 0~5 可解码；
- 侧带 A4 横向尺寸、标记 ID 7~12 可解码；
- 六棱台帽 A4 纵向尺寸、斜面 ID 1~6 + 顶码 0 可解码；
- 60° 斜面（19mm 侧码）单网 + 双联：双联每页 ID 0~6 各 2 次；
- PDF 页面为 A4（MediaBox ≈ 595×842 pt）；
- 非法参数会报错。

用法:
    python tools/_test_print_sheets.py
"""
from __future__ import annotations

import os
import re
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from print_sheets import (  # noqa: E402
    create_crown_sheet, create_side_band_sheet, crown_instructions,
    save_pdf_a4, side_band_instructions,
)
from gen_markers import make_sheet  # noqa: E402

OUT = os.path.join(ROOT, "out", "marker_selftest")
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


def detect_ids_two(image):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary,
                                       cv2.aruco.DetectorParameters())
    _corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return []
    return [int(v) for v in np.asarray(ids).ravel()]


def pdf_media_box(path):
    data = open(path, "rb").read()
    match = re.search(rb"MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]",
                      data)
    if not match:
        return None
    a, b = float(match.group(1)), float(match.group(2))
    return tuple(sorted((a, b)))


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="scope_print_sheets_")
    print(f"OpenCV {cv2.__version__}")

    print("\n[1] 平板标记图（A4 纵向 / 横向 / 紧凑）")
    ids = list(range(6))
    for page, shape in (("a4-portrait", (1754, 1240)),
                        ("a4-landscape", (1240, 1754)),
                        ("compact", None)):
        path = make_sheet("aruco4x4_50", ids, 12.0,
                          os.path.join(tmp, f"sheet_{page}.png"), dpi=150,
                          page=page, pdf=True)
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        check(f"平板图 {page} 尺寸", shape is None or image.shape == shape,
              str(image.shape))
        got = detect_ids(image)
        check(f"平板图 {page} ID 0~5 可解码", got == ids, str(got))
        if page != "compact":
            box = pdf_media_box(path[:-4] + ".pdf")
            check(f"平板图 {page} PDF 为 A4",
                  box is not None and abs(box[0] - 595.28) < 2
                  and abs(box[1] - 841.89) < 2, str(box))

    print("\n[2] 竖直侧带（A4 横向）")
    band = create_side_band_sheet(
        "aruco4x4_50", circumference_mm=204.0, band_height_mm=30.0,
        edge_mm=20.0, marker_count=6, start_id=7, dpi=150)
    check("尺寸 A4 横向 @150dpi",
          band.shape == (1240, 1754), str(band.shape))
    ids = detect_ids(band)
    check("侧带 ID 7~12 可解码", ids == list(range(7, 13)), str(ids))
    band_png = os.path.join(tmp, "sideband.png")
    ok, buf = cv2.imencode(".png", band)
    if ok:
        buf.tofile(band_png)
    band_pdf = save_pdf_a4(os.path.join(tmp, "sideband.pdf"), band,
                           landscape=True, dpi=150)
    data = open(band_pdf, "rb").read()
    check("侧带 PDF 生成", data.startswith(b"%PDF") and len(data) > 10000,
          f"{len(data)} bytes")
    box = pdf_media_box(band_pdf)
    check("侧带 PDF 页面 A4 横向",
          box is not None and abs(box[0] - 595.28) < 2
          and abs(box[1] - 841.89) < 2, str(box))
    info = side_band_instructions("aruco4x4_50", 204.0, 30.0, 20.0, 6, 7, 150)
    check("侧带说明包含周长/ID", "204.00" in info and "7~12" in info)

    print("\n[3] 45° 六棱台帽（A4 纵向）")
    crown = create_crown_sheet(
        "aruco4x4_50", bottom_across_flats_mm=65.5,
        top_across_flats_mm=40.0, bevel_edge_mm=12.0, top_edge_mm=23.0,
        bevel_start_id=1, top_id=0, dpi=150)
    check("尺寸 A4 纵向 @150dpi",
          crown.shape == (1754, 1240), str(crown.shape))
    ids = detect_ids(crown)
    check("斜面 ID 1~6 + 顶码 0 可解码", ids == list(range(0, 7)), str(ids))
    crown_pdf = save_pdf_a4(os.path.join(tmp, "crown.pdf"), crown,
                            landscape=False, dpi=150)
    data = open(crown_pdf, "rb").read()
    check("六棱台帽 PDF 生成",
          data.startswith(b"%PDF") and len(data) > 10000,
          f"{len(data)} bytes")
    box = pdf_media_box(crown_pdf)
    check("六棱台帽 PDF 页面 A4 纵向",
          box is not None and abs(box[0] - 595.28) < 2
          and abs(box[1] - 841.89) < 2, str(box))
    info = crown_instructions("aruco4x4_50", 65.5, 40.0, 12.0, 23.0, 1, 0, 150)
    check("六棱台帽说明包含 β=45/90",
          "β=45" in info and "β=90" in info)

    print("\n[3b] 60° 斜面 + 双联")
    crown60 = create_crown_sheet(
        "aruco4x4_50", bottom_across_flats_mm=65.5,
        top_across_flats_mm=40.0, bevel_edge_mm=19.0, top_edge_mm=23.0,
        bevel_start_id=1, top_id=0, dpi=150, facet_angle_deg=60.0)
    check("60° 单网尺寸 A4 纵向",
          crown60.shape == (1754, 1240), str(crown60.shape))
    ids60 = detect_ids(crown60)
    check("60° 单网 ID 0~6 各 1 次", ids60 == list(range(7)), str(ids60))
    two_up = create_crown_sheet(
        "aruco4x4_50", bottom_across_flats_mm=65.5,
        top_across_flats_mm=40.0, bevel_edge_mm=19.0, top_edge_mm=23.0,
        bevel_start_id=1, top_id=0, dpi=150, facet_angle_deg=60.0,
        copies_per_page=2)
    check("60° 双联尺寸 A4 纵向",
          two_up.shape == (1754, 1240), str(two_up.shape))
    ids2 = detect_ids_two(two_up)
    counts = {mid: ids2.count(mid) for mid in range(7)}
    check("60° 双联 ID 0~6 各 2 次",
          all(counts.get(mid) == 2 for mid in range(7)), str(counts))
    info60 = crown_instructions(
        "aruco4x4_50", 65.5, 40.0, 19.0, 23.0, 1, 0, 150, 60.0)
    check("60° 说明包含 β=60/90",
          "β=60" in info60 and "β=90" in info60)

    print("\n[4] 参数校验")
    try:
        create_side_band_sheet("aruco4x4_50", circumference_mm=40.0,
                               band_height_mm=30.0, edge_mm=20.0,
                               marker_count=6, start_id=7, dpi=150)
        check("侧带节距过小应报错", False)
    except ValueError:
        check("侧带节距过小应报错", True)
    try:
        create_crown_sheet("aruco4x4_50", bottom_across_flats_mm=40.0,
                           top_across_flats_mm=40.0, bevel_edge_mm=12.0,
                           top_edge_mm=23.0, bevel_start_id=1, top_id=0,
                           dpi=150)
        check("底口不大于顶面应报错", False)
    except ValueError:
        check("底口不大于顶面应报错", True)
    try:
        create_crown_sheet("aruco4x4_50", facet_angle_deg=80.0, dpi=150)
        check("斜面角超范围应报错", False)
    except ValueError:
        check("斜面角超范围应报错", True)
    try:
        create_crown_sheet("aruco4x4_50", copies_per_page=3, dpi=150)
        check("每页数量超范围应报错", False)
    except ValueError:
        check("每页数量超范围应报错", True)

    print()
    if FAILS:
        print(f"PRINT SHEETS: FAIL ({len(FAILS)} 项)")
        for name in FAILS:
            print(f"  - {name}")
        return 1
    print("PRINT SHEETS: PASS")
    print(f"输出目录 {tmp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

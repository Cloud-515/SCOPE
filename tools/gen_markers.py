#!/usr/bin/env python
"""生成 ArUco / AprilTag 标记图（手机显示 + 可打印小标记图）。

用法:
    # 手机屏显示用（1500px 标记 + 250px 静区，默认 ID 0）
    python tools/gen_markers.py --mode phone --family aruco4x4_50 --id 0 \
        --out out/markers/aruco_4x4_50_id0.png

    # 可打印平板图（默认 A4 纵向，300 DPI，含 50mm 校验尺，可直接出 PDF）
    python tools/gen_markers.py --mode sheet --family aruco4x4_50 \
        --ids 0-5 --edge-mm 12 --page a4-portrait --pdf \
        --out out/markers/sheet_12mm.png

    # 其他版式：a4-landscape / compact（紧凑图只出 PNG）
    python tools/gen_markers.py --mode sheet --ids 0-5 --edge-mm 12 \
        --page a4-landscape --pdf --out out/markers/sheet_landscape.png

    # 两样都生成
    python tools/gen_markers.py --mode both --out out/markers

    # 竖直侧带（A4 横向，按实测周长）
    python tools/gen_markers.py --mode band --pdf \
        --circumference-mm 204 --band-height-mm 30 --band-edge-mm 20 \
        --count 6 --start-id 7

    # 45° 六棱台帽（A4 纵向，折叠后扣在圆柱端部）
    python tools/gen_markers.py --mode crown --pdf \
        --bottom-across-flats-mm 65.5 --top-across-flats-mm 40 \
        --bevel-edge-mm 12 --top-edge-mm 23 --bevel-start-id 1 --top-id 0

打印说明：打印时选 100%（不要“适应页面”），打印后先用卡尺量底部的 50mm
校验尺，再量每个标记黑色边框外沿的实际边长，把实测值填进配置。
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scope.marker_tool import (  # noqa: E402
    FAMILIES, family_info, generate_marker, marker_with_quiet_zone,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from print_sheets import (  # noqa: E402
    create_crown_sheet, create_side_band_sheet, crown_instructions,
    save_pdf_a4, side_band_instructions,
)


def _write_png(path: str, image: np.ndarray, dpi: int | None = None) -> str:
    """中文路径安全的 PNG 写入（cv2.imwrite 在中文路径会假成功）。"""
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if dpi:
        try:
            from PIL import Image
            mode = "L" if image.ndim == 2 else "RGB"
            img = Image.fromarray(image if image.ndim == 2
                                  else cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            img.save(path, format="PNG", dpi=(int(dpi), int(dpi)))
            return path
        except Exception:                             # noqa: BLE001
            pass
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"PNG 编码失败：{path}")
    buf.tofile(path)
    return path


def _write_text(path: str, text: str) -> str:
    path = os.path.abspath(path)
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(text)
    return path


def make_phone(family: str, marker_id: int, marker_px: int, quiet_px: int,
               out: str) -> str:
    fam = family_info(family)
    if marker_id < 0 or marker_id > int(fam["max_id"]):
        raise SystemExit(f"{fam['display']} 的 ID 范围是 0~{fam['max_id']}")
    image = marker_with_quiet_zone(family, marker_id, marker_px, quiet_px)
    total = marker_px + quiet_px * 2
    path = _write_png(out, image)
    info = (
        f"标记（{fam['display']}, ID {marker_id}）\n"
        f"图片尺寸：{total}x{total} px；标记黑色边框外沿：{marker_px} px；"
        f"四周白色静区：{quiet_px} px。\n\n"
        "使用步骤：\n"
        "1. 传到手机，用图片查看器全屏显示，不要裁切，尽量不要让查看器额外缩放。\n"
        "2. 关闭自动亮度、自动锁屏、自动旋转；屏幕常亮，亮度中等偏低。\n"
        "3. 避免灯光直射屏幕造成反光。\n"
        "4. 用卡尺实测屏幕上“黑色边框外沿”的边长（mm），填进配置 edge_mm。\n"
        "   注意：填实测值，不是逻辑设定值，也不是整张屏幕尺寸。\n"
        "5. 手机临时固定只用于验证；正式使用请用哑光打印标记 + 硬质背板。\n"
    )
    _write_text(os.path.splitext(path)[0] + ".txt", info)
    return path


def make_sheet(family: str, ids: list, edge_mm: float, out: str,
               dpi: int = 300, page: str = "a4-portrait",
               pdf: bool = False) -> str:
    """可打印小标记图（A4 纵向/横向或紧凑图 + 50mm 校验尺）。"""
    fam = family_info(family)
    if not ids:
        raise SystemExit("至少需要 1 个标记 ID")
    if len(ids) > 12:
        raise SystemExit("一次最多生成 12 个标记")
    dpi = int(np.clip(dpi, 72, 1200))
    s = dpi / 25.4
    page = str(page or "a4-portrait").strip().lower()
    if page not in ("a4-portrait", "a4-landscape", "compact"):
        page = "a4-portrait"
    if page == "compact":
        cols = min(3, len(ids))
        rows = int(np.ceil(len(ids) / float(cols)))
        cell_w = int(round(58 * s))
        cell_h = int(round(44 * s))
        margin = int(round(10 * s))
        header_h = int(round(12 * s))
        footer_h = int(round(16 * s))
        width = margin * 2 + cols * cell_w
        height = margin * 2 + header_h + rows * cell_h + footer_h
        grid_left = margin
        grid_top = margin + header_h
        ruler_y = height - margin - footer_h // 2
        page_label = "compact"
    else:
        landscape = page == "a4-landscape"
        page_w, page_h = (297.0, 210.0) if landscape else (210.0, 297.0)
        width = int(round(page_w * s))
        height = int(round(page_h * s))
        margin = int(round(12 * s))
        header_h = int(round(14 * s))
        footer_h = int(round(22 * s))
        cols = ((3 if len(ids) <= 6 else 4) if landscape
                else (2 if len(ids) <= 4 else 3))
        rows = int(np.ceil(len(ids) / float(cols)))
        cell_w = int(round(58 * s))
        cell_h = int(round(44 * s))
        content_w = width - margin * 2
        content_h = height - margin * 2 - header_h - footer_h
        grid_left = margin + max(0, (content_w - cols * cell_w) // 2)
        grid_top = margin + header_h + max(
            0, (content_h - rows * cell_h) // 2)
        ruler_y = height - margin - footer_h // 2
        page_label = "A4 297x210 mm" if landscape else "A4 210x297 mm"
    canvas = np.full((height, width), 255, np.uint8)

    header = (f"{fam['display']} ({fam['dictionary']}) - {page_label} - "
              f"print at 100% / {dpi} DPI - verify 50mm ruler")
    cv2.putText(canvas, header, (margin, margin + int(7 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s / 8.0, 0, 2,
                cv2.LINE_AA)

    for i, mid in enumerate(ids):
        if mid < 0 or mid > int(fam["max_id"]):
            raise SystemExit(f"ID {mid} 超出 {fam['display']} 的范围")
        col, row = i % cols, i // cols
        cell_left = grid_left + col * cell_w
        cell_top = grid_top + row * cell_h
        marker_px = max(20, int(round(edge_mm * s)))
        quiet_px = max(8, int(round(edge_mm / 6.0 * s)))
        left = cell_left + (cell_w - marker_px) // 2
        top = cell_top + (cell_h - marker_px) // 2 + int(4 * s)
        marker = generate_marker(family, mid, marker_px)
        canvas[top:top + marker_px, left:left + marker_px] = marker
        cut = (left - quiet_px, top - quiet_px,
               marker_px + quiet_px * 2, marker_px + quiet_px * 2)
        cv2.rectangle(canvas, (cut[0], cut[1]),
                      (cut[0] + cut[2], cut[1] + cut[3]), 0, 1, cv2.LINE_AA)
        label = f"ID {mid}   black border {edge_mm:g} mm"
        cv2.putText(canvas, label,
                    (left, max(margin, top - quiet_px - int(4 * s))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s / 8.0, 0, 1,
                    cv2.LINE_AA)

    # 50mm 校验尺
    ruler_x = margin
    ruler_len = int(round(50 * s))
    cv2.line(canvas, (ruler_x, ruler_y), (ruler_x + ruler_len, ruler_y), 0, 2)
    for mm in range(0, 51, 5):
        x = ruler_x + int(round(mm * s))
        tick = int((5 if mm % 10 == 0 else 3) * s)
        cv2.line(canvas, (x, ruler_y - tick), (x, ruler_y + tick), 0, 1)
    cv2.putText(canvas, "50 mm check ruler",
                (ruler_x + ruler_len + int(5 * s),
                 ruler_y + int(2 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65 * s / 8.0, 0, 1,
                cv2.LINE_AA)

    path = _write_png(out, canvas, dpi=dpi)
    _write_text(os.path.splitext(path)[0] + ".txt", (
        f"{fam['display']} 环绕小标记打印图（{page_label}）\n"
        f"字典：{fam['dictionary']}，可用 ID 0~{fam['max_id']}\n"
        f"打印设置：100%（不要“适应页面”），图片按 {dpi} DPI 生成。\n"
        "打印后先用卡尺量底部 50mm 校验尺；不是 50mm 就调整缩放重打。\n"
        "再量每个标记黑色边框外沿的实际边长，把实测值填进配置 edge_mm。\n\n"
        "标记清单：\n"
        + "\n".join(f"  ID {mid}: 约 {edge_mm:g} mm" for mid in ids)
        + "\n\n粘贴说明：\n"
        "1. 沿黑色细线裁下，保留四周白色静区。\n"
        "2. 标记上边缘朝向工具顶部，绕圆柱等角粘贴；贴反/旋转时填 inPlaneRotationDeg。\n"
        "3. 曲面按切平面近似；建议贴薄硬质背板，保证标记平整。\n"
        "4. 0 号标记所在半径方向定义为工具 +X；z 从工具底部中心量到标记中心。\n"
    ))
    if pdf and page != "compact":
        save_pdf_a4(os.path.splitext(path)[0] + ".pdf", canvas,
                    landscape=(page == "a4-landscape"), dpi=dpi)
    return path


def _parse_ids(text: str) -> list:
    out = []
    for part in str(text or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 ArUco/AprilTag 标记图")
    ap.add_argument("--mode",
                    choices=["phone", "sheet", "band", "crown", "both"],
                    default="both",
                    help="band=竖直侧带，crown=45°六棱台帽")
    ap.add_argument("--family", default="aruco4x4_50",
                    help="aruco4x4_50 / apriltag36h11 / apriltag25h9 / apriltag16h5")
    ap.add_argument("--id", type=int, default=0, help="phone 模式的标记 ID")
    ap.add_argument("--ids", default="0-5", help="sheet 模式的 ID，如 0-5 或 0,2,4")
    ap.add_argument("--edge-mm", type=float, default=12.0,
                    help="sheet 模式的标记边长（打印后以卡尺实测为准）")
    ap.add_argument("--marker-px", type=int, default=1500,
                    help="phone 模式标记像素边长")
    ap.add_argument("--quiet-px", type=int, default=250,
                    help="phone 模式四周白色静区像素")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--page", default="a4-portrait",
                    choices=["a4-portrait", "a4-landscape", "compact"],
                    help="sheet 模式纸张：A4 纵向（默认）/ A4 横向 / 紧凑图")
    ap.add_argument("--pdf", action="store_true",
                    help="sheet/band/crown 同时输出 A4 PDF（sheet 仅 A4 版式）")
    # ---- 竖直侧带 ----
    ap.add_argument("--circumference-mm", type=float, default=204.0,
                    help="工具身实测周长（软尺；band 模式）")
    ap.add_argument("--band-height-mm", type=float, default=30.0)
    ap.add_argument("--band-edge-mm", type=float, default=20.0)
    ap.add_argument("--count", type=int, default=6, help="band 模式标记数量")
    ap.add_argument("--start-id", type=int, default=7,
                    help="band 模式起始 ID（默认 7，避开旧帽 1~6）")
    # ---- 45° 六棱台帽 ----
    ap.add_argument("--bottom-across-flats-mm", type=float, default=65.5)
    ap.add_argument("--top-across-flats-mm", type=float, default=40.0)
    ap.add_argument("--bevel-edge-mm", type=float, default=12.0)
    ap.add_argument("--top-edge-mm", type=float, default=23.0)
    ap.add_argument("--bevel-start-id", type=int, default=1)
    ap.add_argument("--top-id", type=int, default=0)
    ap.add_argument("--facet-angle-deg", type=float, default=45.0,
                    help="六棱台斜面角 β（10~75°，默认 45）")
    ap.add_argument("--copies-per-page", type=int, default=1, choices=[1, 2],
                    help="crown 每页数量：1=单网，2=上下双联")
    ap.add_argument("--out", default="out/markers",
                    help="输出目录；phone/sheet 也可直接给 .png 路径")
    args = ap.parse_args()

    if args.family not in FAMILIES:
        print(f"未知家族 {args.family}，可用：{', '.join(FAMILIES)}")
        return 2
    print(f"标记家族：{family_info(args.family)['display']}")
    if args.out.lower().endswith((".png", ".pdf")):
        out_dir = os.path.dirname(os.path.abspath(args.out))
    else:
        out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    made = []
    if args.mode in ("phone", "both"):
        if args.out.lower().endswith(".png"):
            phone_out = args.out
        else:
            phone_out = os.path.join(
                args.out, f"{args.family}_id{args.id}_phone.png")
        made.append(make_phone(args.family, args.id, args.marker_px,
                               args.quiet_px, phone_out))
    if args.mode in ("sheet", "both"):
        ids = _parse_ids(args.ids)
        if args.out.lower().endswith(".png"):
            sheet_out = os.path.splitext(args.out)[0] + "_sheet.png"
        else:
            sheet_out = os.path.join(
                args.out,
                f"{args.family}_sheet_{args.edge_mm:g}mm.png")
        made.append(make_sheet(args.family, ids, args.edge_mm, sheet_out,
                               args.dpi, page=args.page, pdf=args.pdf))
    if args.mode == "band":
        try:
            image = create_side_band_sheet(
                args.family, args.circumference_mm, args.band_height_mm,
                args.band_edge_mm, args.count, args.start_id, args.dpi)
        except ValueError as exc:
            print(f"侧带参数错误：{exc}")
            return 2
        if args.out.lower().endswith(".png"):
            band_out = args.out
        else:
            band_out = os.path.join(
                out_dir,
                f"sideband_{args.circumference_mm:g}mm_"
                f"{args.count}x{args.band_edge_mm:g}mm.png")
        _write_png(band_out, image, dpi=args.dpi)
        _write_text(os.path.splitext(band_out)[0] + ".txt",
                    side_band_instructions(
                        args.family, args.circumference_mm,
                        args.band_height_mm, args.band_edge_mm, args.count,
                        args.start_id, args.dpi))
        made.append(band_out)
        if args.pdf:
            pdf_out = os.path.splitext(band_out)[0] + ".pdf"
            save_pdf_a4(pdf_out, image, landscape=True, dpi=args.dpi)
            made.append(pdf_out)
    elif args.mode == "crown":
        try:
            image = create_crown_sheet(
                args.family, args.bottom_across_flats_mm,
                args.top_across_flats_mm, args.bevel_edge_mm, args.top_edge_mm,
                args.bevel_start_id, args.top_id, args.dpi,
                args.facet_angle_deg, args.copies_per_page)
        except ValueError as exc:
            print(f"六棱台帽参数错误：{exc}")
            return 2
        if args.out.lower().endswith(".png"):
            crown_out = args.out
        else:
            crown_out = os.path.join(
                out_dir,
                f"crown_{args.bottom_across_flats_mm:g}x"
                f"{args.top_across_flats_mm:g}_{args.bevel_edge_mm:g}mm_"
                f"beta{args.facet_angle_deg:g}_x{args.copies_per_page}_"
                f"b{args.bevel_start_id}-t{args.top_id}.png")
        _write_png(crown_out, image, dpi=args.dpi)
        _write_text(os.path.splitext(crown_out)[0] + ".txt",
                    crown_instructions(
                        args.family, args.bottom_across_flats_mm,
                        args.top_across_flats_mm, args.bevel_edge_mm,
                        args.top_edge_mm, args.bevel_start_id, args.top_id,
                        args.dpi, args.facet_angle_deg))
        made.append(crown_out)
        if args.pdf:
            pdf_out = os.path.splitext(crown_out)[0] + ".pdf"
            save_pdf_a4(pdf_out, image, landscape=False, dpi=args.dpi)
            made.append(pdf_out)
    for path in made:
        print(f"已生成 {path}")
    print("提醒：正式使用请打印哑光标记；标记边长必须用卡尺实测后填入配置。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

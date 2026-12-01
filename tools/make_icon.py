"""生成 SCOPE 应用图标（SCOPE_App / SCOPE_Studio 共用）。

运行::

    python tools/make_icon.py

产物：
    SCOPE_App/app/assets/scope.ico   多尺寸 Windows 图标
    SCOPE_App/app/assets/scope.png   512px 预览/文档用
    SCOPE_Studio/studio/assets/scope.ico
    SCOPE_Studio/studio/assets/scope.png
"""
from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SIZE = 1024
ICO_SIZES = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]

BG_TOP = (10, 18, 32)
BG_BOTTOM = (21, 42, 70)
RING = (59, 130, 246)
RING_GLOW = (56, 189, 248)
BOARD = (234, 242, 255)
BOARD_EDGE = (147, 197, 253)
CHECK = (22, 163, 74)


def _gradient(w: int, h: int) -> Image.Image:
    img = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(1, h - 1)
        color = tuple(int(BG_TOP[i] * (1 - t) + BG_BOTTOM[i] * t)
                      for i in range(3))
        draw.line([(0, y), (w, y)], fill=color)
    return img


def _rounded_mask(w: int, h: int, radius: int) -> Image.Image:
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, w - 1, h - 1], radius=radius, fill=255)
    return mask


def make(size: int = SIZE) -> Image.Image:
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    mask = _rounded_mask(size, size, int(size * 0.22))
    canvas.paste(_gradient(size, size), (0, 0), mask)

    draw = ImageDraw.Draw(canvas)
    # 顶部柔光
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([int(size * 0.08), int(size * -0.18),
                int(size * 0.92), int(size * 0.46)],
               fill=(56, 189, 248, 30))
    canvas.alpha_composite(glow)

    # 取景环：四段圆弧，留出上下左右缺口
    cx = cy = size / 2
    r_out = size * 0.31
    r_in = r_out - size * 0.052
    bbox = [cx - r_out, cy - r_out, cx + r_out, cy + r_out]
    for start, end in ((8, 82), (98, 172), (188, 262), (278, 352)):
        draw.arc(bbox, start=start, end=end, fill=RING_GLOW,
                 width=int(size * 0.012))
        draw.arc([bbox[0] + size * 0.006, bbox[1] + size * 0.006,
                  bbox[2] - size * 0.006, bbox[3] - size * 0.006],
                 start=start, end=end, fill=RING, width=int(size * 0.038))

    # 四个方向的短刻度，强化“检测/对准”
    tick = size * 0.032
    for angle in (0, 90, 180, 270):
        import math
        rad = math.radians(angle)
        x1 = cx + math.cos(rad) * (r_in - tick)
        y1 = cy + math.sin(rad) * (r_in - tick)
        x2 = cx + math.cos(rad) * (r_in + tick)
        y2 = cy + math.sin(rad) * (r_in + tick)
        draw.line([(x1, y1), (x2, y2)], fill=RING_GLOW,
                  width=int(size * 0.014))

    # 工件/主板：圆角矩形
    bw, bh = size * 0.38, size * 0.22
    box = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
    draw.rounded_rectangle(box, radius=int(size * 0.038), fill=BOARD,
                           outline=BOARD_EDGE, width=int(size * 0.012))
    # 板上的三条槽位/焊环暗示
    for i, (dx, w) in enumerate(((-0.105, 0.055), (0.0, 0.055), (0.105, 0.055))):
        x = cx + size * dx
        draw.rounded_rectangle(
            [x - size * w / 2, cy - size * 0.042,
             x + size * w / 2, cy + size * 0.042],
            radius=int(size * 0.012), outline=(96, 165, 250), width=int(size * 0.009))

    # 完成勾：覆盖在板中央，表示“工步确认”
    pts = [(cx - size * 0.115, cy + size * 0.005),
           (cx - size * 0.025, cy + size * 0.09),
           (cx + size * 0.135, cy - size * 0.085)]
    draw.line(pts, fill=(255, 255, 255), width=int(size * 0.065),
              joint="curve")
    draw.line(pts, fill=CHECK, width=int(size * 0.043), joint="curve")

    # 内边框
    draw.rounded_rectangle(
        [size * 0.035, size * 0.035, size * 0.965, size * 0.965],
        radius=int(size * 0.19), outline=(43, 74, 111, 255),
        width=max(1, int(size * 0.006)))
    return canvas


def main() -> None:
    img = make(SIZE)
    app_dir = ROOT / "SCOPE_App" / "app" / "assets"
    studio_dir = ROOT / "SCOPE_Studio" / "studio" / "assets"
    app_dir.mkdir(parents=True, exist_ok=True)
    studio_dir.mkdir(parents=True, exist_ok=True)
    ico_path = app_dir / "scope.ico"
    png_path = app_dir / "scope.png"
    img.resize((512, 512), Image.LANCZOS).save(png_path)
    img.save(ico_path, format="ICO", sizes=ICO_SIZES)
    shutil.copy2(ico_path, studio_dir / "scope.ico")
    shutil.copy2(png_path, studio_dir / "scope.png")
    print("icon", ico_path, ico_path.stat().st_size)
    print("preview", png_path)


if __name__ == "__main__":
    main()

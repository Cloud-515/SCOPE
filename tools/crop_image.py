"""裁剪底图/帧的局部区域并保存，便于放大查看细节。

用法:
    python tools/crop_image.py frames/stable/plate_t26.4_s1.jpg 150,280,850,470 out.jpg
"""
import sys

import cv2
import numpy as np


def main() -> None:
    src = sys.argv[1]
    x, y, w, h = [int(v) for v in sys.argv[2].split(",")]
    dst = sys.argv[3] if len(sys.argv) > 3 else "frames/crop.jpg"
    img = cv2.imread(src)
    if img is None:
        raise SystemExit(f"无法读取 {src}")
    crop = img[y:y + h, x:x + w].copy()
    # 叠加局部网格（每 50px 一条细线，每 100px 标注绝对坐标）
    for cx in range(0, w, 50):
        ax = x + cx
        color = (0, 0, 255) if ax % 100 == 0 else (0, 140, 255)
        cv2.line(crop, (cx, 0), (cx, h), color, 1)
        if ax % 100 == 0:
            cv2.putText(crop, str(ax), (cx + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    for cy in range(0, h, 50):
        ay = y + cy
        color = (0, 0, 255) if ay % 100 == 0 else (0, 140, 255)
        cv2.line(crop, (0, cy), (w, cy), color, 1)
        if ay % 100 == 0:
            cv2.putText(crop, str(ay), (2, cy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.imwrite(dst, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    print(f"写入 {dst}  ({w}x{h}) 来源 {src} 区域 ({x},{y},{w},{h})")


if __name__ == "__main__":
    main()

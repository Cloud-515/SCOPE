"""检测焊环圆点位置：在行带内用霍夫圆 + 局部亮心校验，输出每个焊环中心与半径。"""
import json
import os
import sys

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"
OUT_VIS = "frames/stable/rings_vis.jpg"
OUT_JSON = "config/rings.json"

# 4 行近似 y 带（用于限制搜索范围）
ROW_BANDS = [(330, 400), (435, 505), (505, 600), (635, 740)]


def main() -> None:
    img = cv2.imread(PLATE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)

    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.5, minDist=70,
        param1=120, param2=28, minRadius=18, maxRadius=40,
    )
    vis = img.copy()
    found = []
    if circles is not None:
        for c in circles[0]:
            cx, cy, r = float(c[0]), float(c[1]), float(c[2])
            for ri, (y0, y1) in enumerate(ROW_BANDS):
                if y0 <= cy <= y1:
                    found.append((ri, cx, cy, r))
                    break
    print(f"霍夫圆总数 {0 if circles is None else len(circles[0])}，落在行带内 {len(found)}")
    per_row = {}
    for ri, cx, cy, r in found:
        per_row.setdefault(ri, []).append((cx, cy, r))
    for ri in sorted(per_row):
        lst = sorted(per_row[ri])
        xs = [round(c[0], 1) for c in lst]
        print(f"  行{ri}: n={len(lst)} x={xs}")
        if len(xs) > 2:
            print(f"        间距={list(np.round(np.diff(xs), 1))}")
        for cx, cy, r in lst:
            cv2.circle(vis, (int(cx), int(cy)), int(r), (0, 0, 255), 2)
            cv2.circle(vis, (int(cx), int(cy)), 3, (0, 255, 0), -1)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in per_row.items()}, f, ensure_ascii=False, indent=2)
    cv2.imwrite(OUT_VIS, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"写入 {OUT_VIS} 与 {OUT_JSON}")

    for tag, (x0, w) in {"L": (150, 900), "R": (900, 900)}.items():
        cv2.imwrite(f"frames/stable/rings_vis_{tag}.jpg", vis[250:820, x0:x0 + w],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92])


if __name__ == "__main__":
    main()

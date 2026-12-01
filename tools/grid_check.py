"""在底图上叠加候选网格竖线/横线并裁剪，用于目视校验网格与焊盘的对齐。"""
import json
import sys

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"
img = cv2.imread(PLATE)

stats = json.load(open("config/fpc_grid.json", encoding="utf-8"))
best = max(stats, key=lambda s: s["n"])
cols = best["xs"]
rows = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [360, 500, 710]
slope = best["slope"]
x_ref = cols[0]
crop = sys.argv[2] if len(sys.argv) > 2 else None
dst = sys.argv[3] if len(sys.argv) > 3 else "frames/grid_check.jpg"

vis = img.copy()
for c in cols:
    cv2.line(vis, (int(c), 250), (int(c), 800), (0, 0, 255), 2)
    cv2.putText(vis, str(int(c)), (int(c) - 25, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
for r in rows:
    y_at = lambda x: int(r + slope * (x - x_ref))
    cv2.line(vis, (150, y_at(150)), (1800, y_at(1800)), (0, 255, 0), 2)
    cv2.putText(vis, str(r), (155, y_at(155) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

if crop:
    x, y, w, h = [int(v) for v in crop.split(",")]
    vis = vis[y:y + h, x:x + w]
cv2.imwrite(dst, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
print(f"写入 {dst}  列线={[int(c) for c in cols]}")
print(f"行线(在 x={x_ref} 处的 y)={rows} 斜率={slope}")

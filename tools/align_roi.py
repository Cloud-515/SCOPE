"""ROI 自动微调：以“框内焊盘掩膜覆盖率”为目标，扫描每行的最佳 x/y 偏移。"""
import json

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"
img = cv2.imread(PLATE)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
S = hsv[:, :, 1].astype(np.float32)
pad = ((gray > 160) & (S < 80)).astype(np.float32)

roi = json.load(open("config/roi.json", encoding="utf-8"))
rings = roi["roi_weld_rings"]
rows = {}
for r in rings:
    rows.setdefault(r["row"], []).append(r["rect"])

pad_small = cv2.GaussianBlur(pad, (9, 9), 0)

def score(rects, dx, dy):
    """框内亮区均值 - 框外环带均值（差值越大说明框越贴合焊盘）。"""
    inner, outer = [], []
    for x, y, w, h in rects:
        x0, y0 = int(x + dx), int(y + dy)
        x1, y1 = int(x + w + dx), int(y + h + dy)
        if x0 < 0 or y0 < 0 or x1 >= pad_small.shape[1] or y1 >= pad_small.shape[0]:
            continue
        inner.append(pad_small[y0:y1, x0:x1].mean())
        m = 12
        box = pad_small[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
        outer.append(box.mean())
    if not inner:
        return -9
    return float(np.mean(inner) - np.mean(outer))

for ri in sorted(rows):
    rects = rows[ri]
    best = None
    for dy in range(-70, 71, 2):
        for dx in range(-50, 51, 2):
            s = score(rects, dx, dy)
            if best is None or s > best[0]:
                best = (s, dx, dy)
    # 打印该行的扫描曲线（固定最佳 dx，看 dy 方向）
    dy_curve = [(dy, round(score(rects, best[1], dy), 3)) for dy in range(-70, 71, 10)]
    print(f"行{ri}: 最佳 offset dx={best[1]:+d} dy={best[2]:+d} 得分={best[0]:.3f}  "
          f"(基准 y={rects[0][1]:.0f}, x={rects[0][0]:.0f})")
    print(f"     dy 曲线: {dy_curve}")

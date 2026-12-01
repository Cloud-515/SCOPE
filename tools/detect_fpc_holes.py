"""通过黄色 FPC 条上的椭圆孔定位焊盘列相位与间距（高对比度特征，比焊盘本身可靠）。"""
import json
import os

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"
img = cv2.imread(PLATE)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
V, S, Hh = hsv[:, :, 2].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 0].astype(np.int16)

yellow = ((Hh > 15) & (Hh < 35) & (S > 90)).astype(np.uint8)
yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
cnts, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
strips = [c for c in cnts if cv2.contourArea(c) > 20000]
strips.sort(key=lambda c: cv2.boundingRect(c)[1])
print(f"找到黄色条带 {len(strips)} 条")

vis = img.copy()
all_stats = []
for si, c in enumerate(strips):
    x, y, w, h = cv2.boundingRect(c)
    print(f"\n条带{si}: bbox=({x},{y},{w},{h}) 面积={cv2.contourArea(c):.0f}")
    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 255), 2)
    subm = (yellow[y:y + h, x:x + w] > 0) & (V[y:y + h, x:x + w] < 140)
    subm = subm.astype(np.uint8) * 255
    subm = cv2.morphologyEx(subm, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    ecnts, _ = cv2.findContours(subm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    holes = []
    for e in ecnts:
        area = cv2.contourArea(e)
        if area < 400 or area > 6000:
            continue
        ex, ey, ew, eh = cv2.boundingRect(e)
        if ew / max(eh, 1) < 1.2:
            continue
        cx, cy = ex + ew / 2 + x, ey + eh / 2 + y
        holes.append((cx, cy, ew, eh, area))
    holes.sort()
    print(f"  椭圆孔 {len(holes)} 个: " + ", ".join(f"{int(hx)}" for hx, _, _, _, _ in holes))
    if len(holes) > 2:
        xs = np.array([hh[0] for hh in holes])
        d = np.diff(xs)
        print(f"  间距={list(np.round(d, 1))} 中位={np.median(d):.1f} 均值={d.mean():.1f}")
        ys = np.array([hh[1] for hh in holes])
        A = np.polyfit(xs, ys, 1)
        print(f"  孔中心连线斜率={A[0]:+.4f} ({np.degrees(np.arctan(A[0])):+.2f}°)")
        all_stats.append(dict(bbox=(x, y, w, h), n=len(holes), xs=xs.tolist(),
                              pitch=float(np.median(d)), slope=float(A[0])))
    for hx, hy, ew, eh, area in holes:
        cv2.circle(vis, (int(hx), int(hy)), 8, (0, 0, 255), 2)
        cv2.circle(vis, (int(hx), int(hy)), 2, (0, 255, 0), -1)

cv2.imwrite("frames/stable/fpc_vis.jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
os.makedirs("config", exist_ok=True)
with open("config/fpc_grid.json", "w", encoding="utf-8") as f:
    json.dump(all_stats, f, ensure_ascii=False, indent=2)
print("\n写入 frames/stable/fpc_vis.jpg 与 config/fpc_grid.json")

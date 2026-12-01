"""焊点（焊环中心）自动检测：黑帽变换定位焊盘上的深色圆点，再按行直线拟合。

输出工件网格参数（每行的起止点、间距、方块尺寸），供生成 roi_weld_rings 网格使用。
"""
import json
import os
import sys

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"
OUT_VIS = "frames/stable/weld_detect_vis.jpg"
OUT_JSON = "config/weld_grid.json"
ROI = (150, 300, 1750, 780)   # 只在工件上表面范围内搜索 (x0, y0, x1, y1)


def main() -> None:
    img = cv2.imread(PLATE)
    x0, y0, x1, y1 = ROI
    sub = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)

    # 黑帽：亮底上的暗斑（焊点）
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    bh = cv2.GaussianBlur(bh, (5, 5), 0)
    for thr in (60, 50, 40, 30):
        mask = (bh > thr).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 250 or area > 6000:
                continue
            per = cv2.arcLength(c, True)
            if per <= 0:
                continue
            circ = 4 * np.pi * area / (per * per)
            if circ < 0.55:
                continue
            (cx, cy), r = cv2.minEnclosingCircle(c)
            if r < 8 or r > 50:
                continue
            cands.append((cx + x0, cy + y0, r, circ, area))
        print(f"黑帽阈值 {thr}: 候选焊点 {len(cands)}")
        if cands:
            break

    vis = img.copy()
    pts = np.array([[c[0], c[1]] for c in cands])
    # 按行聚类：以 y 排序后按间距分组（考虑轻微倾斜，用 40px 容差）
    order = np.argsort(pts[:, 1])
    rows, cur = [], []
    for i in order:
        if not cur:
            cur = [i]
            continue
        if pts[i, 1] - np.mean([pts[j, 1] for j in cur]) < 45:
            cur.append(i)
        else:
            rows.append(cur)
            cur = [i]
    if cur:
        rows.append(cur)

    print(f"\n聚成 {len(rows)} 行：")
    grid = []
    for ri, r in enumerate(rows):
        if len(r) < 5:
            continue
        p = pts[r]
        xs = p[:, 0]
        # 直线拟合 y = a + b x
        A = np.polyfit(xs, p[:, 1], 1)
        xs_sorted = np.sort(xs)
        d = np.diff(xs_sorted)
        pitch = float(np.median(d))
        # 用中位间距判断是否存在缺漏
        gaps = d / pitch
        print(f"  行{ri}: n={len(r):2d} y≈{p[:,1].mean():6.1f} x {xs.min():6.0f}~{xs.max():6.0f} "
              f"间距中位={pitch:6.1f} 平均r={np.mean([c[2] for c in (cands[i] for i in r)]):4.1f} "
              f"倾斜={np.degrees(np.arctan(A[0])):+.2f}° 间距倍数分布={np.round(gaps,2)[:20]}")
        grid.append(dict(row=ri, n=len(r), y_mean=float(p[:, 1].mean()),
                         slope=float(A[0]), intercept=float(A[1]), pitch=pitch,
                         x_min=float(xs.min()), x_max=float(xs.max())))
        for idx in r:
            cx, cy, rr, cc, aa = cands[idx]
            cv2.circle(vis, (int(cx), int(cy)), int(rr) + 6, (0, 0, 255), 2)
            cv2.circle(vis, (int(cx), int(cy)), 2, (0, 255, 0), -1)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(grid, f, ensure_ascii=False, indent=2)
    cv2.imwrite(OUT_VIS, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"\n写入 {OUT_VIS} 与 {OUT_JSON}")


if __name__ == "__main__":
    main()

"""从稳像底图中自动提取 ROI 特征：焊盘（焊环）网格、工件外框、四角、两长边。

思路：焊盘是“高亮度 + 低饱和”的金属面，阈值化后做形态学清理与轮廓筛选，
再按行聚类、用中位间距补齐，得到规整网格。
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PLATE = "frames/stable/plate_t26.4_s1.jpg"
OUT_VIS = "frames/stable/detect_vis.jpg"
OUT_JSON = "config/roi_auto.json"


def detect_pads(img: np.ndarray):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    mask = ((v > 118) & (s < 75)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pads = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 3500 or area > 40000:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not (0.45 < w / h < 2.2):
            continue
        rect = cv2.minAreaRect(c)
        (_, _), (rw, rh), _ = rect
        if rw * rh <= 0 or area / (rw * rh) < 0.65:
            continue
        if min(w, h) < 55:
            continue
        pads.append((x, y, w, h, area))
    return pads, mask


def cluster_rows(pads, tol=60):
    pads = sorted(pads, key=lambda p: p[1] + p[3] / 2)
    rows = []
    for p in pads:
        cy = p[1] + p[3] / 2
        placed = False
        for r in rows:
            if abs(np.mean([q[1] + q[3] / 2 for q in r]) - cy) < tol:
                r.append(p)
                placed = True
                break
        if not placed:
            rows.append([p])
    rows.sort(key=lambda r: np.mean([q[1] + q[3] / 2 for q in r]))
    return [sorted(r, key=lambda q: q[0]) for r in rows if len(r) >= 4]


def main() -> None:
    img = cv2.imread(PLATE)
    if img is None:
        raise SystemExit(f"无法读取 {PLATE}")
    pads, mask = detect_pads(img)
    rows = cluster_rows(pads)

    vis = img.copy()
    for p in pads:
        x, y, w, h, _ = p
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)

    print(f"检出候选焊盘 {len(pads)} 个，聚成 {len(rows)} 行")
    report = []
    for i, r in enumerate(rows):
        cx = [q[0] + q[2] / 2 for q in r]
        cy = [q[1] + q[3] / 2 for q in r]
        ww = [q[2] for q in r]
        hh = [q[3] for q in r]
        diffs = np.diff(cx)
        pitch = float(np.median(diffs)) if len(diffs) else 0.0
        report.append(dict(row=i, count=len(r), y_mean=float(np.mean(cy)), y_std=float(np.std(cy)),
                           w_med=float(np.median(ww)), h_med=float(np.median(hh)),
                           x_min=float(cx[0]), x_max=float(cx[-1]), pitch=pitch))
        print(f"  行{i}: 数量={len(r):2d} y={np.mean(cy):6.1f}(±{np.std(cy):4.1f}) "
              f"尺寸={np.median(ww):.0f}x{np.median(hh):.0f} x范围={cx[0]:.0f}~{cx[-1]:.0f} 间距={pitch:.1f}")
        cv2.putText(vis, f"row{i} n={len(r)}", (int(cx[0]) - 40, int(np.mean(cy))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

    if report:
        ys = [r["y_mean"] for r in report]
        x0 = min(r["x_min"] for r in report)
        x1 = max(r["x_max"] for r in report)
        hh = max(r["h_med"] for r in report)
        print(f"\n工件上表面范围估计: x {x0:.0f}~{x1:.0f}, 行中心 y {ys}")

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"pads": pads, "rows": report}, f, ensure_ascii=False, indent=2)
    cv2.imwrite(OUT_VIS, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cv2.imwrite("frames/stable/detect_mask.jpg", mask)
    print(f"\n写入 {OUT_VIS} 与 {OUT_JSON}")


if __name__ == "__main__":
    main()

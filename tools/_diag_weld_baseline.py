"""用已保存的矫正帧比较：基线差分能否把"新画的笔迹"与静态暗结构分开。

基线取 t=34 的 rect_34.png；后续帧 rect_*.png。
输出每个时刻全 52 环的 dark_new 占比与最长线段分布，以及重点环的时间序列。
"""
import json
import os

import cv2
import numpy as np

OUT = os.path.join("frames", "_diag")
TIMES = [34, 42, 50, 58, 64, 72, 80, 86]
PICK = ["R0C0", "R0C6", "R1C0", "R2C5", "R3C4", "R3C12"]


def ring_polys():
    d = json.load(open("config/calib/CL01.json", encoding="utf-8"))
    board = d["groups"][0]["rois"][0]["quad"]
    rings = d["groups"][3]["rois"]
    H = cv2.getPerspectiveTransform(
        np.float32(board).reshape(4, 2),
        np.float32([[0, 0], [1300, 0], [1300, 430], [0, 430]]))
    out = {}
    for r in rings:
        pts = cv2.perspectiveTransform(np.float32(r["quad"]).reshape(-1, 1, 2), H).reshape(-1, 2)
        out[r["name"]] = pts
    return out


def crop_poly(gray, hsv, poly, pad=6):
    x0, y0 = np.floor(poly.min(0)).astype(int) - pad
    x1, y1 = np.ceil(poly.max(0)).astype(int) + pad
    h, w = gray.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    g = gray[y0:y1, x0:x1]
    v = hsv[y0:y1, x0:x1, 2]
    s = hsv[y0:y1, x0:x1, 1]
    m = np.zeros(g.shape, np.uint8)
    cv2.fillPoly(m, [np.round(poly - np.array([x0, y0], np.float32)).astype(np.int32)], 255)
    return g, v, s, m > 0


def line_stats(mask):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    best_len, best_thick, best_area = 0.0, 0.0, 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 10:
            continue
        if area > best_area:
            best_area = area
            best_len = float(max(w, h))
            best_thick = float(area / max(1.0, best_len))
    return best_len, best_thick, best_area


def main():
    polys = ring_polys()
    base = cv2.imread(os.path.join(OUT, "rect_34.png"))
    assert base is not None
    base_gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    base_hsv = cv2.cvtColor(base, cv2.COLOR_BGR2HSV)

    base_patch = {}
    for name, poly in polys.items():
        g, v, s, m = crop_poly(base_gray, base_hsv, poly)
        pad = m & (v > 120) & (s < 80)
        if pad.sum() < 50:
            pad = m
        med = float(np.median(g[pad]))
        base_patch[name] = (g.astype(np.float32), pad, med)

    print("time  n_mark>=.03  p50/p90 dark_new   maxline p50/p90   (all 52 rings)")
    rows = {}
    for t in TIMES:
        img = cv2.imread(os.path.join(OUT, "rect_%d.png" % t))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        vals = []
        lens = []
        for name, poly in polys.items():
            bg, pad, bmed = base_patch[name]
            g, v, s, m = crop_poly(gray, hsv, poly)
            if g.shape != bg.shape:
                vals.append(0.0)
                lens.append(0.0)
                continue
            cmed = float(np.median(g[pad]))
            gain = bmed / max(1.0, cmed)
            cur = g.astype(np.float32) * gain
            d = np.clip(bg - cur, 0, 255)
            dark_new = (d > 35) & pad
            ratio = float(dark_new.sum() / max(1, pad.sum()))
            ln, th, area = line_stats(dark_new)
            vals.append(ratio)
            lens.append(ln)
            rows.setdefault(name, []).append((t, ratio, ln, th, area))
        vals = np.array(vals)
        lens = np.array(lens)
        print("%4d  %5d          %.3f/%.3f          %4.0f/%4.0f" %
              (t, int((vals >= 0.03).sum()), np.percentile(vals, 50),
               np.percentile(vals, 90), np.percentile(lens, 50), np.percentile(lens, 90)))

    print("\nper-ring time series (dark_new ratio / max line len):")
    for name in PICK:
        print(name)
        for (t, r, ln, th, area) in rows.get(name, []):
            print("  t=%2d  ratio=%.3f len=%4.0f thick=%.1f area=%d" % (t, r, ln, th, area))


if __name__ == "__main__":
    main()

"""对 _weld_mark_audit 的 before/+0.5/+2/+5 图做“新细线”测量，
找出点亮后仍没有线的环（= 提前点亮）。

用法: python tools/_weld_audit_score.py
输出 out/_weld_audit/score.csv 与 score_summary.txt
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "_weld_audit")
SCALE = 5
LABEL = 22  # 5x 图上顶部标签高度


def load(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = img[LABEL:, :, :]
    return cv2.cvtColor(cv2.resize(img, None, fx=1.0 / SCALE, fy=1.0 / SCALE,
                                   interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)


def grad(img):
    gx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, 3)
    return cv2.magnitude(gx, gy)


def shift(base, cur, r=4):
    bg = grad(base)
    ig = grad(cur)
    ip = cv2.copyMakeBorder(ig, r, r, r, r, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(ip, bg, cv2.TM_CCOEFF_NORMED)
    _, sc, _, loc = cv2.minMaxLoc(res)
    if sc < 0.2 or res[r, r] >= sc - 0.02:
        return 0, 0
    return loc[0] - r, loc[1] - r


def new_line_pixels(before, after):
    """before→after 新出现的细暗线像素数（自动对齐/曝光归一）。"""
    if before is None or after is None:
        return 0
    H = min(before.shape[0], after.shape[0])
    W = min(before.shape[1], after.shape[1])
    b = before[:H, :W]
    a = after[:H, :W]
    dx, dy = shift(b, a)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    b_w = cv2.warpAffine(b, M, (W, H), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    p85b = float(np.percentile(b_w, 85)) or 1.0
    p85a = float(np.percentile(a, 85)) or 1.0
    gain = p85a / p85b
    diff = b_w.astype(np.float32) * gain - a.astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    center = (((yy - H / 2) / max(1.0, H * 0.32)) ** 2
              + ((xx - W / 2) / max(1.0, W * 0.32)) ** 2) <= 1.0
    cand = (diff > 25) & (a < 0.86 * b_w) & center
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((1, 1), np.uint8)) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
    total = 0
    for k in range(1, n):
        x, y, bw, bh, area = st[k]
        length = max(bw, bh)
        thick = area / max(1.0, length)
        if area < 4 or length < 3 or length > 50 or thick > 7:
            continue
        comp = (lab[y:y + bh, x:x + bw] == k).astype(np.uint8)
        if cv2.distanceTransform(comp, cv2.DIST_L2, 3).max() > 5.6:
            continue
        total += int(area)
    return total


def main() -> None:
    rows = []
    for name in [r["ring"] for r in csv.DictReader(
            open(os.path.join(OUT, "rings.csv"), encoding="utf-8-sig"))]:
        b = load(os.path.join(OUT, f"{name}_ref.png"))
        if b is None:
            b = load(os.path.join(OUT, f"{name}_before.png"))
        scores = {}
        for tag in ("p05", "p2", "p5"):
            scores[tag] = new_line_pixels(b, load(os.path.join(OUT, f"{name}_{tag}.png")))
        first = "p05" if scores["p05"] >= 5 else (
            "p2" if scores["p2"] >= 5 else ("p5" if scores["p5"] >= 5 else "none"))
        early = {"p05": 0.0, "p2": 1.5, "p5": 4.5, "none": 99.0}[first]
        rows.append(dict(ring=name, **scores, first=first, early_s=early))
    with open(os.path.join(OUT, "score.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["ring", "p05", "p2", "p5", "first", "early_s"])
        w.writeheader()
        w.writerows(rows)
    lines = [
        f"p05<5 (点亮后 0.5s 无线): {[r['ring'] for r in rows if r['p05'] < 5]}",
        f"p2<5 (点亮后 2s 无线): {[r['ring'] for r in rows if r['p2'] < 5]}",
        f"p5<5 (点亮后 5s 无线): {[r['ring'] for r in rows if r['p5'] < 5]}",
    ]
    for r in rows:
        lines.append(f"{r['ring']:6s} p05={r['p05']:4d} p2={r['p2']:4d} "
                     f"p5={r['p5']:4d} first={r['first']}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT, "score_summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt)


if __name__ == "__main__":
    main()

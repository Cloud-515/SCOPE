# -*- coding: utf-8 -*-
"""参数组合残差测试：CL01 两条带在“已撕”视频上必须 0 块，合成贴纸必须命中。"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
from scope.roi import PlaneHomography  # noqa: E402

OUT = os.path.join(ROOT, "out", "_probe_sticker")
cal = json.load(io.open(os.path.join(ROOT, "config", "calib", "CL01.json"), encoding="utf-8"))
groups = {g["name"]: g for g in cal["groups"]}
ph = PlaneHomography(groups["main_board"]["rois"][0]["quad"], cal["rectified_size"])

CAND = [
    dict(h=(24, 38), s_max=210, ch_max=130),
    dict(h=(24, 38), s_max=175, ch_max=115),
    dict(h=(25, 36), s_max=175, ch_max=110),
    dict(h=(26, 34), s_max=180, ch_max=110),
    dict(h=(24, 38), s_max=165, ch_max=105),
]

AREA_MIN, SIDE_MIN, SIDE_MAX, AR_MAX, FILL_MIN = 400, 12, 150, 6.0, 0.35


def poly_rect(poly, W, H):
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int)
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def count(bgr, poly, p, morph=True):
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = poly_rect(poly, W, H)
    crop = bgr[y0:y1, x0:x1]
    pm = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(pm, [np.int32(np.round(poly - [x0, y0]))], 255)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (p["h"][0], 55, 140), (p["h"][1], p["s_max"], 255))
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    ch = np.minimum(g, r) - b
    m[(ch < 40) | (ch > p["ch_max"])] = 0
    m &= pm
    if morph:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = []
    for j in range(1, n):
        bx, by, bw, bh, a = [int(v) for v in st[j]]
        if a < AREA_MIN or a > 20000 or min(bw, bh) < SIDE_MIN or max(bw, bh) > SIDE_MAX:
            continue
        if max(bw, bh) / max(1, min(bw, bh)) > AR_MAX or a / (bw * bh) < FILL_MIN:
            continue
        if bx <= 0 or bx + bw >= crop.shape[1] - 1:
            continue
        keep.append((a, (bx, by, bw, bh)))
    return keep


def all_polys():
    out = []
    for e in groups["long_edges"]["rois"]:
        poly = cv2.perspectiveTransform(np.array(e["quad"], np.float32).reshape(-1, 1, 2),
                                        ph.H_board).reshape(-1, 2)
        out.append((e["name"], poly))
    return out


frames = []
cap = cv2.VideoCapture(os.path.join(tempfile.gettempdir(), "scope_ref.mp4"))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
for t in (10, 12, 15, 20, 26, 30, 37, 45, 52, 60, 66):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, fr = cap.read()
    if ok:
        frames.append((t, cv2.warpPerspective(fr, ph.H_board, ph.rect_size,
                                              flags=cv2.INTER_LINEAR,
                                              borderMode=cv2.BORDER_REPLICATE)))
cap.release()

print("== 负样本：已撕视频（每格=块数，总计必须 0）")
for p in CAND:
    tot, detail = 0, []
    for t, rect in frames:
        for name, poly in all_polys():
            k = count(rect, poly, p)
            if k:
                tot += len(k)
                detail.append("t=%.0f%s:%d" % (t, name[:2], len(k)))
    print("  h=%s S<=%3d ch<=%3d -> 总 %2d  %s"
          % (p["h"], p["s_max"], p["ch_max"], tot, " ".join(detail[:8])))

# 合成正样本：贴到 CL01 近带导轨（黑台阶 y≈352-378）与远带
src = cv2.imread(os.path.join(OUT, "user_0.png"))
hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
b, g, r = [src[:, :, i].astype(np.int16) for i in range(3)]
m = (cv2.inRange(hsv, (20, 60, 150), (40, 200, 255)) > 0) & ((np.minimum(g, r) - b) >= 40)
ys, xs = np.where(m)
t0 = src[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
a0 = (m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8)

print("\n== 正样本（合成，贴纸 60x24 与 90x26）")
for tw, th in ((60, 24), (90, 26)):
    tape = cv2.resize(t0, (tw, th), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.resize(a0, (tw, th), interpolation=cv2.INTER_LINEAR)
    base = frames[2][1].copy()          # t=15
    for px, py in ((360, 352), (700, 350), (980, 353)):
        a = (alpha.astype(np.float32) / 255.0)[:, :, None]
        dst = base[py:py + th, px:px + tw]
        base[py:py + th, px:px + tw] = (dst * (1 - a) + tape * a).astype(np.uint8)
    for p in CAND:
        res = [(name, count(base, poly, p)) for name, poly in all_polys()]
        print("  %dx%d h=%s S<=%3d ch<=%3d -> %s"
              % (tw, th, p["h"], p["s_max"], p["ch_max"],
                 " | ".join("%s:%d" % (n[:2], len(k)) for n, k in res)))

"""检查 24/26.4/40/50/60/66s 矫正图之间的几何残差。"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

OUT = r"E:\c#code\SCOPE\out\_weld_ref"
tags = ["24_0", "26_4", "40_0", "50_0", "60_0", "66_0"]
imgs = {}
for tag in tags:
    p = os.path.join(OUT, f"rect_{tag}.png")
    imgs[tag] = cv2.imread(p)
    if imgs[tag] is None:
        print("missing", p)

base = cv2.cvtColor(imgs["26_4"], cv2.COLOR_BGR2GRAY).astype(np.float32)
orb = cv2.ORB_create(3000)
kb, db = orb.detectAndCompute(imgs["26_4"], None)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
for tag in tags:
    g = cv2.cvtColor(imgs[tag], cv2.COLOR_BGR2GRAY).astype(np.float32)
    k, d = orb.detectAndCompute(imgs[tag], None)
    m = bf.match(db, d)
    m = sorted(m, key=lambda x: x.distance)[:1200]
    src = np.float32([kb[x.queryIdx].pt for x in m]).reshape(-1, 1, 2)
    dst = np.float32([k[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)
    M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    inl = int(mask.sum()) if mask is not None else 0
    if M is None:
        print(tag, "no fit", len(m))
        continue
    s = float(np.sqrt(M[0, 0] ** 2 + M[1, 0] ** 2))
    ang = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    print(f"{tag}: matches={len(m)} inliers={inl} scale={s:.4f} angle={ang:+.3f} "
          f"tx={M[0,2]:+.2f} ty={M[1,2]:+.2f}")
    warped = cv2.warpAffine(g, M, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR)
    err = np.abs(warped - base)
    print(f"   after align: mean|diff|={err.mean():.2f} p95={np.percentile(err,95):.2f}")

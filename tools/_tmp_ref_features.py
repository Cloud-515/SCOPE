"""分析参考截图的可分特征（有螺丝 vs 无螺丝）。"""
import glob
import os

import cv2
import numpy as np

REF = "视频内拧螺丝参考"
OUT = "out/screw_diag/refanalyze"
os.makedirs(OUT, exist_ok=True)


def feat(im: np.ndarray, name: str):
    h, w = im.shape[:2]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    # 中心区域：避开右侧金属支架
    cx0, cx1 = int(w * 0.12), int(w * 0.72)
    cy0, cy1 = int(h * 0.18), int(h * 0.88)
    vv = v[cy0:cy1, cx0:cx1]
    ss = s[cy0:cy1, cx0:cx1]
    bright = ((vv > 150) & (ss < 80)).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bright, 8)
    best = None
    for k in range(1, n):
        a = int(stats[k, cv2.CC_STAT_AREA])
        if a < 8:
            continue
        if best is None or a > best[2]:
            best = (k, stats[k], a)
    if best is None:
        print(f"{name}: no bright blob")
        return
    k, st, a = best
    x, y, bw, bh = int(st[0]), int(st[1]), int(st[2]), int(st[3])
    m = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    per = cv2.arcLength(cnts[0], True) if cnts else 1.0
    hull = cv2.convexHull(cnts[0]) if cnts else None
    sol = a / max(1.0, cv2.contourArea(hull)) if hull is not None else 0.0
    circ = 4 * np.pi * a / (per * per) if per > 0 else 0.0
    bright_ratio_center = float(bright.mean())
    comp_v = float(vv[lab == k].mean())
    # 螺丝头高光：组件内亮度标准差（平垫片 vs 立体螺丝）
    comp_std = float(vv[lab == k].std())
    # 暗影：组件 bbox 下方 25% 的暗像素占比
    pad = vv[min(y + int(bh * 0.75), vv.shape[0] - 1):, x:x + bw]
    dark = float((pad < 100).mean()) if pad.size else 0.0
    # 边缘能量（立体感）
    gx = cv2.Sobel(vv, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(vv, cv2.CV_32F, 0, 1, ksize=3)
    grad = float(np.mean(np.hypot(gx, gy)))
    print(f"{name:14s} a={a:4d} bbox={bw:2d}x{bh:2d} fill={a / max(1, bw * bh):.2f} "
          f"sol={sol:.2f} circ={circ:.2f} bright={bright_ratio_center:.2f} "
          f"vmean={comp_v:.0f} vstd={comp_std:.0f} dark={dark:.2f} grad={grad:.0f}")
    vis = im.copy()
    cv2.rectangle(vis, (cx0 + x, cy0 + y), (cx0 + x + bw, cy0 + y + bh), (0, 255, 0), 1)
    cv2.imwrite(os.path.join(OUT, name + "_vis.png"), cv2.resize(vis, None, fx=4, fy=4,
                interpolation=cv2.INTER_NEAREST))


for path in sorted(glob.glob(os.path.join(REF, "*.png"))):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
    feat(im, os.path.splitext(os.path.basename(path))[0])

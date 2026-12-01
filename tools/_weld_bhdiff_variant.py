"""对差分图（base*gain - cur）做黑帽：只保留“新出现的细暗脊”，
静态印刷暗记/整片光照变化在差分里是 0 或宽平台，黑帽响应低。
"""
from __future__ import annotations

import sys

import cv2
import numpy as np

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
from scope.config.store import ConfigStore  # noqa: E402
from scope.detectors import WeldMarkDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

OUT = ROOT + r"\out\_weld_cl01"
store = ConfigStore(ROOT + r"\config")
roi = RoiConfig(store.load_calibration("CL01").to_roi_dict())
params = dict(store.load_recipe("RP01").detector_params().get("weld_mark", {}))
a = cv2.imread(OUT + r"\rect_24.png")
b = cv2.imread(OUT + r"\rect_66.png")
ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)


def align_base(ba, bb, pad_px=12):
    def grad(x):
        gx = cv2.Sobel(x.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(x.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy)
    tg, ig = grad(ba), grad(bb)
    ip = cv2.copyMakeBorder(ig, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(ip, tg, cv2.TM_CCOEFF_NORMED)
    _, sc, _, loc = cv2.minMaxLoc(res)
    dx, dy = loc[0] - pad_px, loc[1] - pad_px
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(ba, M, (ba.shape[1], ba.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), sc, (dx, dy)


def eval_img(img, ref, label, thr_bh=15):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY) if ref.ndim == 3 else ref
    hits = []
    rows = []
    for name_idx, r in enumerate(roi.rings):
        g = WeldMarkDetector(roi, **params)._geom[name_idx]
        x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
        poly = g["poly"]
        ba = ref[y0:y1, x0:x1]
        bb = img[y0:y1, x0:x1]
        ba_w, sc, (dx, dy) = align_base(ba, bb)
        gain = float(np.percentile(bb, 85) / max(1.0, np.percentile(ba_w, 85)))
        expected = ba_w.astype(np.float32) * gain
        diff = expected - bb.astype(np.float32)
        d8 = np.clip(diff, 0, 255).astype(np.uint8)
        bd = cv2.morphologyEx(d8, cv2.MORPH_BLACKHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        cand = ((bd > thr_bh) & (diff > 10) & (bb < 0.97 * expected)
                & (expected > 60) & poly & (bb <= 245))
        n, lab, st, cent = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
        best = 0
        for k in range(1, n):
            x, y, bw, bh_, area = st[k]
            length = max(bw, bh_)
            thick = area / max(1.0, length)
            if area >= 4 and 3 <= length <= 50 and 0.8 <= thick <= 7:
                comp = (lab[y:y+bh_, x:x+bw] == k).astype(np.uint8)
                dtt = cv2.distanceTransform(comp, cv2.DIST_L2, 3)
                if dtt.max() <= 5.6:
                    best = max(best, int(area))
        rows.append((r.name, sc, dx, dy, int(cand.sum()), best))
        if best >= 4:
            hits.append(r.name)
    print(f"[{label}] bh_diff thr={thr_bh} hits={len(hits)}/52 "
          f"misses={[r.name for r in roi.rings if r.name not in hits]}")
    return rows


for t in (8, 12, 15, 20):
    eval_img(a, a, "24s", t)
    eval_img(b, a, "66s", t)

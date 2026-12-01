"""用黑帽（细暗线先验）+ 基线差分，在 24s/66s 对上验证能否 52/52 且 24s 0/52。"""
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


def eval_img(img, ref, label):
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
        # 增益
        gain = float(np.percentile(bb, 85) / max(1.0, np.percentile(ba_w, 85)))
        expected = ba_w.astype(np.float32) * gain
        diff = expected - bb.astype(np.float32)
        bh = cv2.morphologyEx(bb, cv2.MORPH_BLACKHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        glow = (expected < 60) | (bb > 0.97 * expected) | (bb > 245)
        cand = ((bh > 45) & (diff > 12) & poly & ~glow)
        # 细线过滤：面积/长度/厚度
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
    print(f"[{label}] hits={len(hits)}/52 misses={[r.name for r in roi.rings if r.name not in hits]}")
    for row in rows:
        if row[0] in ("R0C0", "R0C1", "R1C1", "R1C2", "R1C6", "R1C10", "R2C3",
                      "R3C5", "R3C11"):
            print("   ", row)


eval_img(a, a, "24s(no ink)")
eval_img(b, a, "66s(drawn)")

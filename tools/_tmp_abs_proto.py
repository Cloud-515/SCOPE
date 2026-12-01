"""原型：绝对判据（金属亮核 + 最近中心连通域）在序列上的判定结果。"""
import sys

import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "out/screw_diag/seq/patches_e1.2_s2.npz"
data = np.load(path)
times = data["times"]
E3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def classify(p: np.ndarray, params=None):
    pr = dict(v_floor=110, s_max=95, area_screw=0.026, side_screw=0.16,
              fill_min=0.40, area_hole=0.0025, side_hole=0.115,
              contrast_min=22.0, pad_lo=55, pad_hi=212)
    if params:
        pr.update(params)
    S = p.shape[0]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    metal = ((v > pr["v_floor"]) & (s < pr["s_max"])).astype(np.uint8)
    core = cv2.erode(metal, E3, iterations=1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(core, 8)
    c0 = (S - 1) / 2.0
    candidates = []
    for k in range(1, n):
        x, y, w, h, a = (int(stats[k, 0]), int(stats[k, 1]), int(stats[k, 2]),
                         int(stats[k, 3]), int(stats[k, 4]))
        if a < max(6, int(0.002 * S * S)):
            continue
        if x <= 1 or y <= 1 or x + w >= S - 1 or y + h >= S - 1:
            continue
        if a > 0.30 * S * S or max(w, h) > 0.75 * S:
            continue
        d = float(np.hypot(cent[k][0] - c0, cent[k][1] - c0))
        candidates.append((d, k, a, min(w, h), max(w, h), a / max(1, w * h)))
    if not candidates:
        return "unknown", 0, 0, 0, 0
    d, k, a, mn, mx, fill = min(candidates, key=lambda z: z[0])
    pad_vals = v[core == 0]
    pad_med = float(np.median(pad_vals)) if pad_vals.size else 0.0
    mean_v = float(v[lab == k].mean())
    contrast = mean_v - pad_med
    if not (pr["pad_lo"] <= pad_med <= pr["pad_hi"]):
        return "unknown", a, mn, fill, contrast
    if contrast < pr["contrast_min"]:
        return "unknown", a, mn, fill, contrast
    if fill < pr["fill_min"]:
        return "unknown", a, mn, fill, contrast
    if a >= pr["area_screw"] * S * S and mn >= pr["side_screw"] * S:
        return "screw", a, mn, fill, contrast
    if a >= pr["area_hole"] * S * S and mn <= pr["side_hole"] * S:
        return "hole", a, mn, fill, contrast
    return "unknown", a, mn, fill, contrast


for ci in range(4):
    arr = data[f"c{ci}"]
    print(f"\n=== c{ci}")
    last = -1.0
    runs = {"screw": 0, "hole": 0}
    first_hole = first_screw = None
    early_hole = None
    for k, t in enumerate(times):
        label, a, mn, fill, contrast = classify(arr[k])
        if label in runs:
            runs[label] += 1
            other = "hole" if label == "screw" else "screw"
            runs[other] = 0
            if label == "hole" and runs["hole"] >= 5 and first_hole is None:
                first_hole = t
                if t < 8.0:
                    early_hole = t
            if label == "screw" and runs["screw"] >= 5 and first_screw is None:
                first_screw = t
        else:
            runs["screw"] = runs["hole"] = 0
        if t - last >= 0.25:
            last = t
            print(f"{t:5.2f} {label:7s} a={a:4d} mn={mn:2d} fill={fill:.2f} c={contrast:5.1f}"
                  f"  run(s/h)={runs['screw']}/{runs['hole']}")
    print(f"  -> first screw={first_screw} first hole(confirmed)={first_hole} early={early_hole}")

"""原型 v5：最终规则（亮核面积/尺寸/阴影）+ 时序投票。"""
import cv2
import numpy as np
from collections import deque

E3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def measure(p):
    S = p.shape[0]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    neutral = s < 95
    pad = (float(np.percentile(v[neutral], 35)) if neutral.any()
           else float(np.percentile(v, 35)))
    thr = max(110.0, pad + 30.0)
    metal = ((v > thr) & (s < 95)).astype(np.uint8)
    core = cv2.erode(metal, E3, iterations=1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(core, 8)
    cands = []
    for k in range(1, n):
        x, y, w, h, a = (int(stats[k, 0]), int(stats[k, 1]), int(stats[k, 2]),
                         int(stats[k, 3]), int(stats[k, 4]))
        if a < max(6, int(0.0010 * S * S)):
            continue
        if x <= 1 or y <= 1 or x + w >= S - 1 or y + h >= S - 1:
            continue
        if a > 0.30 * S * S or max(w, h) > 0.75 * S:
            continue
        d = float(np.hypot(cent[k][0] - (S - 1) / 2, cent[k][1] - (S - 1) / 2))
        cands.append((d, k, a, min(w, h), max(w, h), a / max(1, w * h)))
    info = dict(a=0, mn=0, mx=0, fill=0.0, c=0.0, pad=pad, shadow=0.0, d=0.0)
    if not cands:
        return "unknown", info
    d, k, a, mn, mx, fill = min(cands, key=lambda z: z[0])
    contrast = float(v[lab == k].mean()) - pad
    x, y = int(stats[k, 0]), int(stats[k, 1])
    y0 = min(S - 1, y + int(stats[k, 3]))
    y1 = min(S, y0 + max(3, int(stats[k, 3] * 0.8)))
    band = v[y0:y1, x:x + int(stats[k, 2])]
    shadow = float((band < pad - 45).mean()) if band.size else 0.0
    info.update(a=a, mn=mn, mx=mx, fill=fill, c=contrast, shadow=shadow, d=d)
    if not (55 <= pad <= 215) or contrast < 18 or fill < 0.40:
        return "unknown", info
    if shadow >= 0.22 and a >= 0.008 * S * S and mn >= 0.07 * S:
        return "screw", info
    if a >= 0.020 * S * S and mn >= 0.20 * S and mx <= 0.60 * S:
        return "screw", info
    if (a >= 0.0010 * S * S and mn <= 0.18 * S and mx <= 0.34 * S
            and shadow < 0.12):
        return "hole", info
    return "unknown", info


def run(path, fps_eff):
    data = np.load(path)
    times = data["times"]
    win = max(8, int(round(1.2 * fps_eff)))
    print(f"win={win}")
    for ci in range(4):
        arr = data[f"c{ci}"]
        labels = []
        prev = None
        for p in arr:
            lab, info = measure(p)
            g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
            motion = 0.0 if prev is None else float((cv2.absdiff(g, prev) > 18).mean())
            prev = g
            if motion > 0.18:
                lab = "unknown"
            labels.append(lab)
        hist = deque(maxlen=win)
        run_h = 0
        seen_screw = False
        first_h = first_s = None
        latched = False
        for k, t in enumerate(times):
            lab = labels[k]
            hist.append(lab)
            if lab == "screw":
                run_h = 0
                if not seen_screw and sum(1 for x in hist if x == "screw") >= 3:
                    seen_screw = True
                    first_s = t
            elif lab == "hole":
                run_h += 1
            else:
                run_h = 0
            if latched:
                continue
            if seen_screw:
                ok = run_h >= max(4, int(round(0.4 * fps_eff)))
            else:
                n_h = sum(1 for x in hist if x == "hole")
                n_s = sum(1 for x in hist if x == "screw")
                ok = len(hist) >= win * 0.8 and n_h >= win * 0.8 and n_s == 0
            if ok:
                first_h = t
                latched = True
        seq = "".join({"screw": "S", "hole": "H", "unknown": "."}[x] for x in labels)
        print(f"c{ci}: screw={first_s} hole={first_h}")
        print("  H-map:", "".join(seq[:int(8 * fps_eff)]))


run("out/screw_diag/seq/patches_e1.2_s2.npz", 15.0)

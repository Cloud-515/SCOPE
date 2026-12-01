"""原型 v3：低饱和像素 p35 作为垫片基线 + 长宽比判据；打印候选长宽。"""
import glob
import os
import sys

import cv2
import numpy as np

E3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def classify(p: np.ndarray, params=None, verbose=False):
    pr = dict(delta=30.0, v_floor=110, s_ref=95, s_metal=95,
              area_screw=0.020, side_screw=0.14, maxside_screw=0.48,
              fill_min=0.40, area_hole=0.0012, side_hole=0.12,
              elong_hole=1.7, contrast_min=18.0, pad_lo=55, pad_hi=215)
    if params:
        pr.update(params)
    S = p.shape[0]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    neutral = s < pr["s_ref"]
    pad_level = (float(np.percentile(v[neutral], 35)) if neutral.any()
                 else float(np.percentile(v, 35)))
    thr = max(pr["v_floor"], pad_level + pr["delta"])
    metal = ((v > thr) & (s < pr["s_metal"])).astype(np.uint8)
    core = cv2.erode(metal, E3, iterations=1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(core, 8)
    c0 = (S - 1) / 2.0
    cands = []
    for k in range(1, n):
        x, y, w, h, a = (int(stats[k, 0]), int(stats[k, 1]), int(stats[k, 2]),
                         int(stats[k, 3]), int(stats[k, 4]))
        if a < max(6, int(pr["area_hole"] * S * S * 0.7)):
            continue
        if x <= 1 or y <= 1 or x + w >= S - 1 or y + h >= S - 1:
            continue
        if a > 0.30 * S * S or max(w, h) > 0.75 * S:
            continue
        d = float(np.hypot(cent[k][0] - c0, cent[k][1] - c0))
        cands.append((d, k, a, min(w, h), max(w, h), a / max(1, w * h)))
    info = dict(pad=pad_level, thr=thr, n=len(cands))
    if not cands:
        info.update(a=0, mn=0, mx=0, fill=0.0, c=0.0)
        return "unknown", info
    d, k, a, mn, mx, fill = min(cands, key=lambda z: z[0])
    mean_v = float(v[lab == k].mean())
    contrast = mean_v - pad_level
    info.update(a=a, mn=mn, mx=mx, fill=fill, c=contrast, d=d)
    if not (pr["pad_lo"] <= pad_level <= pr["pad_hi"]):
        return "unknown", info
    if contrast < pr["contrast_min"] or fill < pr["fill_min"]:
        return "unknown", info
    if (a >= pr["area_screw"] * S * S and mn >= pr["side_screw"] * S
            and mx <= pr["maxside_screw"] * S):
        return "screw", info
    if (a >= pr["area_hole"] * S * S and mn <= pr["side_hole"] * S
            and mx <= 0.55 * S and mx / max(1.0, mn) >= pr["elong_hole"]):
        return "hole", info
    return "unknown", info


def show_refs():
    print("\n### 参考截图")
    for path in sorted(glob.glob("视频内拧螺丝参考/*.png")):
        im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if im.shape[2] == 4:
            im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
        label, i = classify(im)
        name = os.path.basename(path)
        print(f"{name:14s} -> {label:7s} a={i['a']:4d} mn={i['mn']:3d} mx={i['mx']:3d} "
              f"fill={i['fill']:.2f} c={i['c']:5.1f} pad={i['pad']:.0f} "
              f"size={im.shape[1]}x{im.shape[0]}")


def show_seq():
    path = sys.argv[1] if len(sys.argv) > 1 else "out/screw_diag/seq/patches_e1.2_s2.npz"
    data = np.load(path)
    times = data["times"]
    for ci in range(4):
        arr = data[f"c{ci}"]
        runs = {"screw": 0, "hole": 0}
        first_hole = first_screw = early = None
        hist = []
        for k, t in enumerate(times):
            label, i = classify(arr[k])
            hist.append((t, label, i))
            if label in runs:
                runs[label] += 1
                runs["hole" if label == "screw" else "screw"] = 0
                if label == "hole" and runs["hole"] >= 8 and first_hole is None:
                    first_hole = t
                    if t < 8.0:
                        early = t
                if label == "screw" and runs["screw"] >= 8 and first_screw is None:
                    first_screw = t
            else:
                runs["screw"] = runs["hole"] = 0
        print(f"\n=== c{ci} first screw={first_screw} hole={first_hole} early={early}")
        last = -1.0
        for t, label, i in hist:
            if t - last < 0.5:
                continue
            last = t
            print(f"  {t:5.2f} {label:7s} a={i['a']:4d} {i['mn']:2d}x{i['mx']:3d} "
                  f"fill={i['fill']:.2f} c={i['c']:5.1f} pad={i['pad']:.0f} d={i.get('d', 0):.1f}")


if __name__ == "__main__":
    show_refs()
    show_seq()

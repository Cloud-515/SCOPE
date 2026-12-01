"""原型 v2：以整块中位亮度为垫片基线，亮核阈值相对化；支持任意 patch 尺寸。"""
import glob
import os
import sys

import cv2
import numpy as np

E3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def classify(p: np.ndarray, params=None):
    pr = dict(delta=32.0, v_floor=110, s_max=95, area_screw=0.022,
              side_screw=0.14, fill_min=0.40, area_hole=0.0020,
              side_hole=0.12, contrast_min=20.0, pad_lo=55, pad_hi=215)
    if params:
        pr.update(params)
    S = p.shape[0]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    pad_med = float(np.median(v))
    thr = max(pr["v_floor"], pad_med + pr["delta"])
    metal = ((v > thr) & (s < pr["s_max"])).astype(np.uint8)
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
    if not cands:
        return "unknown", 0, 0, 0, 0, pad_med
    d, k, a, mn, mx, fill = min(cands, key=lambda z: z[0])
    mean_v = float(v[lab == k].mean())
    contrast = mean_v - pad_med
    if not (pr["pad_lo"] <= pad_med <= pr["pad_hi"]):
        return "unknown", a, mn, fill, contrast, pad_med
    if contrast < pr["contrast_min"] or fill < pr["fill_min"]:
        return "unknown", a, mn, fill, contrast, pad_med
    if a >= pr["area_screw"] * S * S and mn >= pr["side_screw"] * S:
        return "screw", a, mn, fill, contrast, pad_med
    if a >= pr["area_hole"] * S * S and mn <= pr["side_hole"] * S:
        return "hole", a, mn, fill, contrast, pad_med
    return "unknown", a, mn, fill, contrast, pad_med


def show_refs():
    print("\n### 参考截图")
    for path in sorted(glob.glob("视频内拧螺丝参考/*.png")):
        im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if im.shape[2] == 4:
            im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
        label, a, mn, fill, c, pad = classify(im)
        name = os.path.basename(path)
        print(f"{name:14s} -> {label:7s} a={a:4d} mn={mn:3d} fill={fill:.2f} "
              f"c={c:5.1f} pad={pad:.0f} size={im.shape[1]}x{im.shape[0]}")


def show_seq():
    path = sys.argv[1] if len(sys.argv) > 1 else "out/screw_diag/seq/patches_e1.2_s2.npz"
    data = np.load(path)
    times = data["times"]
    for ci in range(4):
        arr = data[f"c{ci}"]
        runs = {"screw": 0, "hole": 0}
        first_hole = first_screw = early = None
        labels = []
        for k, t in enumerate(times):
            label, a, mn, fill, c, pad = classify(arr[k])
            if label in runs:
                runs[label] += 1
                runs["hole" if label == "screw" else "screw"] = 0
                if label == "hole" and runs["hole"] >= 6 and first_hole is None:
                    first_hole = t
                    if t < 8.0:
                        early = t
                if label == "screw" and runs["screw"] >= 6 and first_screw is None:
                    first_screw = t
            else:
                runs["screw"] = runs["hole"] = 0
            labels.append(label)
        print(f"\n=== c{ci} first screw={first_screw} hole={first_hole} early={early}")
        # 每 0.5s 打印一次状态
        last = -1.0
        for k, t in enumerate(times):
            if t - last < 0.5:
                continue
            last = t
            lab, a, mn, fill, c, pad = classify(arr[k])
            print(f"  {t:5.2f} {lab:7s} a={a:4d} mn={mn:2d} fill={fill:.2f} c={c:5.1f} pad={pad:.0f}")


if __name__ == "__main__":
    if "--refs" in sys.argv:
        show_refs()
    else:
        show_refs()
        show_seq()

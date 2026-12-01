"""原型 v4：最终候选规则 + 时序投票，评估各角判出时间。"""
import sys
from collections import deque

import cv2
import numpy as np

E3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def measure(p, prev=None):
    S = p.shape[0]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    neutral = s < 95
    pad_level = (float(np.percentile(v[neutral], 35)) if neutral.any()
                 else float(np.percentile(v, 35)))
    thr = max(110.0, pad_level + 30.0)
    metal = ((v > thr) & (s < 95)).astype(np.uint8)
    core = cv2.erode(metal, E3, iterations=1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(core, 8)
    c0 = (S - 1) / 2.0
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
        d = float(np.hypot(cent[k][0] - c0, cent[k][1] - c0))
        cands.append((d, k, a, min(w, h), max(w, h), a / max(1, w * h)))
    if not cands:
        return "unknown", dict(a=0, mn=0, mx=0, fill=0, c=0, pad=pad_level, d=0)
    d, k, a, mn, mx, fill = min(cands, key=lambda z: z[0])
    contrast = float(v[lab == k].mean()) - pad_level
    info = dict(a=a, mn=mn, mx=mx, fill=fill, c=contrast, pad=pad_level, d=d)
    if not (55 <= pad_level <= 215):
        return "unknown", info
    if contrast < 18 or fill < 0.40:
        return "unknown", info
    if a >= 0.020 * S * S and mn >= 0.20 * S and mx <= 0.60 * S:
        return "screw", info
    if a >= 0.0010 * S * S and mn <= 0.18 * S and mx <= 0.34 * S:
        return "hole", info
    return "unknown", info


def run(path, fps_eff):
    data = np.load(path)
    times = data["times"]
    win = max(8, int(round(1.2 * fps_eff)))
    for ci in range(4):
        arr = data[f"c{ci}"]
        labels, infos = [], []
        prev_gray = None
        for k in range(len(times)):
            p = arr[k]
            lab, inf = measure(p)
            g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
            motion = 0.0 if prev_gray is None else float(
                (cv2.absdiff(g, prev_gray) > 18).mean())
            prev_gray = g
            if motion > 0.18:                       # 手/工具经过：本帧不判
                lab = "unknown"
            labels.append(lab)
            infos.append((inf, motion))
        # 状态机
        hist = deque(maxlen=win)
        run_h = 0
        seen_screw = False
        first_hole = first_screw = None
        latched = False
        for k, t in enumerate(times):
            lab = labels[k]
            hist.append(lab)
            if lab == "screw":
                run_h = 0
                if not seen_screw and sum(1 for x in hist if x == "screw") >= 5:
                    seen_screw = True
                    first_screw = t
            elif lab == "hole":
                run_h += 1
            else:
                run_h = 0
            if latched:
                continue
            if seen_screw:
                ok = run_h >= max(4, int(0.3 * fps_eff))
            else:
                n_hole = sum(1 for x in hist if x == "hole")
                n_screw = sum(1 for x in hist if x == "screw")
                ok = len(hist) >= win * 0.8 and n_hole >= win * 0.8 and n_screw == 0
            if ok:
                first_hole = t
                latched = True
        print(f"c{ci}: first screw={first_screw} first hole={first_hole}"
              f"  (win={win} frames)")
        # 打印 0-8s 的标签序列，检查早锁
        seq = "".join({"screw": "S", "hole": "H", "unknown": "."}[x] for x in labels)
        print("  0-8s:", "".join(seq[:int(8 * fps_eff)]))


if __name__ == "__main__":
    run("out/screw_diag/seq/patches_e1.2_s2.npz", 15.0)

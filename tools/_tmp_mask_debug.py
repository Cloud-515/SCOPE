"""把某帧某个角的 patch、金属掩膜、候选连通域画出来（诊断用）。"""
import sys

import cv2
import numpy as np

path = "out/screw_diag/seq/patches_e1.2_s2.npz"
ci = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ts = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "14.4,17.1").split(",")]
data = np.load(path)
times = data["times"]
arr = data[f"c{ci}"]
E3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
rows = []
for t in ts:
    k = int(np.argmin(np.abs(times - t)))
    p = arr[k]
    S = p.shape[0]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    neutral = s < 95
    pad = float(np.percentile(v[neutral], 35)) if neutral.any() else float(np.percentile(v, 35))
    thr = max(110, pad + 30)
    metal = ((v > thr) & (s < 95)).astype(np.uint8)
    core = cv2.erode(metal, E3, 1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(core, 8)
    vis = p.copy()
    for kk in range(1, n):
        x, y, w, h, a = (int(stats[kk, 0]), int(stats[kk, 1]), int(stats[kk, 2]),
                         int(stats[kk, 3]), int(stats[kk, 4]))
        if a < 6:
            continue
        color = (0, 0, 255) if max(w, h) > 0.5 * S else (0, 255, 0)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 1)
        cv2.putText(vis, f"{w}x{h}", (x, max(12, y - 2)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.32, color, 1, cv2.LINE_AA)
    cv2.drawMarker(vis, (S // 2, S // 2), (255, 0, 255), cv2.MARKER_CROSS, 8, 1)
    big = cv2.resize(vis, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    cv2.putText(big, f"c{ci} {times[k]:.2f}s thr={thr:.0f} pad={pad:.0f}",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    rows.append(big)
img = np.hstack(rows)
ok, buf = cv2.imencode(".png", img)
if ok:
    name = f"out/screw_diag/mask_c{ci}.png"
    buf.tofile(name)
    print("saved", name, img.shape)

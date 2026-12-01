import sys

import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "out/screw_diag/seq/patches_e1.2_s2.npz"
data = np.load(path)
times = data["times"]
want = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else
                           "9.0,10.5,13.9,16.0,20.0").split(",")]
for ci in range(4):
    arr = data[f"c{ci}"]
    tiles = []
    for t in want:
        k = int(np.argmin(np.abs(times - t)))
        p = arr[k]
        big = cv2.resize(p, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
        cv2.putText(big, f"c{ci} {times[k]:.1f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(big)
    sheet = np.hstack(tiles)
    ok, buf = cv2.imencode(".png", sheet)
    if ok:
        name = f"out/screw_diag/seq/look_c{ci}.png"
        buf.tofile(name)
        print("saved", name, sheet.shape)

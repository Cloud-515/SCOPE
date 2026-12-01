import json
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig

for path in ("config/calib/CL01.json", "config/calib/CL01.json.bak",
             "config/calib/CL01.json.before_edge_fix",
             "config/calib/CL01.json.before_sticker"):
    data = json.load(open(path, encoding="utf-8-sig"))
    r = RoiConfig(data)
    print("\n==", path, "ref_t", data.get("reference_time"),
          "rect", data.get("rectified_size"), "rows",
          data.get("grid", {}).get("rows"), "cols",
          data.get("grid", {}).get("cols"))
    ys = {}
    for ring in r.rings:
        p = cv2.perspectiveTransform(
            ring.quad.reshape(-1, 1, 2).astype(np.float32), r.H_board).reshape(-1, 2)
        c = p.mean(axis=0)
        row = int(ring.name.split("C")[0][1:])
        ys.setdefault(row, []).append(c[1])
    for row in sorted(ys):
        print(f"  row{row} y {np.min(ys[row]):.1f}..{np.max(ys[row]):.1f} "
              f"mean {np.mean(ys[row]):.1f}")

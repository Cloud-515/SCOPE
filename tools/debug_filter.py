import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.detectors import WeldMarkDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

r = RoiConfig.load("config/roi.json")
d = WeldMarkDetector(r, preink_mode="accept")
i = next(k for k, s in enumerate(d.states) if s.name == "R0C3")
g = d._geom[i]
h, w = r.rect_size[1], r.rect_size[0]
gray = np.full((h, w), 60, np.uint8)
crop = gray[g["y0"]:g["y1"], g["x0"]:g["x1"]]
crop[g["poly"]] = 200
cx, cy = int((g["x0"] + g["x1"]) / 2), int((g["y0"] + g["y1"]) / 2)
cv2.line(gray, (cx - 10, cy), (cx + 10, cy), 0, 2)
v = gray.copy()
s = np.zeros_like(gray)
y0, y1, x0, x1 = g["y0"], g["y1"], g["x0"], g["x1"]
b = d._build_base(i, [(gray[y0:y1, x0:x1], v[y0:y1, x0:x1],
                       s[y0:y1, x0:x1], 0.0)] * 10)
m = (b["bh"] >= d.blackhat_thresh).astype(np.uint8)
n, lab, st, ct = cv2.connectedComponentsWithStats(m, 8)
m4 = (lab == 4).astype(np.uint8)
dt = cv2.distanceTransform(b["region"].astype(np.uint8), cv2.DIST_L2, 3)

orig = {k: getattr(d, k) for k in
        ("line_area_min", "line_len_min", "line_len_max",
         "line_w_min", "line_w_max", "line_elong")}
print("orig", orig)


def run(**override):
    for k, v in orig.items():
        setattr(d, k, v)
    for k, v in override.items():
        setattr(d, k, v)
    return int(d._filter_lines(m4, b["region"], None, dt, core=None,
                               pad_mask=None).sum())


print("all orig", run())
for k in orig:
    print("only", k, run(**{k: (1 if "min" in k else 999 if "max" in k else 0)}))

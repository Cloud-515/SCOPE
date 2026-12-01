import sys
import numpy as np

sys.path.insert(0, r"E:\c#code\SCOPE")
from scope.config.store import ConfigStore
from scope.roi import RoiConfig

s = ConfigStore(r"E:\c#code\SCOPE\config")
cal = s.load_calibration("CL01")
r1 = RoiConfig(cal.to_roi_dict())
r2 = RoiConfig.load(r"E:\c#code\SCOPE\config\roi.json")
print("CL01 ref", r1.reference_time, "rect", r1.rect_size, "rings", len(r1.rings))
print("roi  ref", r2.reference_time, "rect", r2.rect_size, "rings", len(r2.rings))
print("board CL", r1.board_quad.round(1).tolist())
print("board rj", r2.board_quad.round(1).tolist())
d = [float(np.abs(np.array(a.quad) - np.array(b.quad)).max())
     for a, b in zip(r1.rings, r2.rings)]
print("ring quad max diff", max(d), "median", float(np.median(d)))
print("ring order same:", [a.name for a in r1.rings] == [b.name for b in r2.rings])
a = np.array(r1.ring_rects, float)
b = np.array(r2.ring_rects, float)
d = np.abs(a - b)
print("rectified rect max diff per col", d.max(axis=0), "mean", d.mean(axis=0))
print("first5 CL", r1.ring_rects[:5])
print("first5 rj", r2.ring_rects[:5])

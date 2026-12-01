"""同一帧重建基线后再喂同一帧，检查是否有任何环产生线证据。"""
from __future__ import annotations

import sys

import cv2

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
from scope.config.store import ConfigStore  # noqa: E402
from scope.detectors import WeldMarkDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

ref = cv2.imread(ROOT + r"\out\_weld_cl01\rect_30.5.png")
store = ConfigStore(ROOT + r"\config")
roi = RoiConfig(store.load_calibration("CL01").to_roi_dict())
params = dict(store.load_recipe("RP01").detector_params().get("weld_mark", {}))
params["keep_debug"] = 1
weld = WeldMarkDetector(roi, **params)
print("rebuilt", weld.rebuild_baseline([ref] * 30))
for f in range(10):
    weld.update(ref, t=f / 30.0, active=True)
    n_line = sum(1 for d in weld._dbg if d.get("line", 0) > 0)
    n_score = sum(1 for d in weld._dbg if d.get("score", 0) > 0)
    marks = [s.name for s in weld.states if s.marked]
    states = {}
    for s in weld.states:
        states[s.state] = states.get(s.state, 0) + 1
    print(f"f={f} line>0={n_line} score>0={n_score} marked={len(marks)} {states}")
    for name in ("R0C0", "R0C1", "R1C6", "R1C10", "R2C3"):
        j = next(j for j, r in enumerate(roi.rings) if r.name == name)
        print("   ", name, weld._dbg[j], "st=", weld.states[j].state,
              "ev=", weld.states[j].line_ratio)

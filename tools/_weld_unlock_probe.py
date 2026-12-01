"""用解锁前帧(30.5s)建基线，喂解锁后帧(31.5/32.5s)，看是否有环误标。"""
from __future__ import annotations

import sys

import cv2

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
from scope.config.store import ConfigStore  # noqa: E402
from scope.detectors import WeldMarkDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

store = ConfigStore(ROOT + r"\config")
roi = RoiConfig(store.load_calibration("CL01").to_roi_dict())
params = dict(store.load_recipe("RP01").detector_params().get("weld_mark", {}))
ref = cv2.imread(ROOT + r"\out\_weld_cl01\rect_30.5.png")
for name in ("31.5", "32.5"):
    img = cv2.imread(ROOT + rf"\out\_weld_cl01\rect_{name}.png")
    weld = WeldMarkDetector(roi, **params)
    print(f"\n[{name}] rebuilt", weld.rebuild_baseline([ref] * 30))
    first = {}
    for f in range(150):
        t = f / 30.0
        weld.update(img, t=t, active=True)
        for s in weld.states:
            if s.marked and s.name not in first:
                first[s.name] = round(t, 2)
        if f % 30 == 0:
            print(f"  t={t:.0f}s marked={weld.marked_count}/52")
    print(f"[{name}] marked={weld.marked_count}/52 times={first}")

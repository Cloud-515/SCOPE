"""测量四角螺丝检测器单帧耗时（不含跟踪/其它工步）。"""
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.config.store import ConfigStore
from SCOPE_App.app.services.engine import EnginePipeline

store = ConfigStore("config")
eng = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                     store.load_calibration("CL01"))
pipe = eng.pipe
eng.seek(0)
for _ in range(20):
    ok, f = eng.read()
    if not ok:
        break
    eng.track(f)
frames = []
for _ in range(80):
    ok, f = eng.read()
    if not ok:
        break
    eng.track(f)
    frames.append(f)
r2f = pipe.tracker.ref_to_frame_matrix()
t0 = time.perf_counter()
for f in frames:
    pipe.corners.update_frame(f, r2f, warmup=False,  active=True, t=0.0)
dt = (time.perf_counter() - t0) / len(frames) * 1000
print(f"corner update_frame: {dt:.2f} ms/frame  (4 corners, patch {pipe.corners.patch_size})")

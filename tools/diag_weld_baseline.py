"""保存焊环基线图，判断“早画”是否被算进基线。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.config import ConfigStore, compile_plan  # noqa: E402
from scope.pipeline import PipelineConfig, ScopePipeline  # noqa: E402

t_end = float(sys.argv[1]) if len(sys.argv) > 1 else 45.0
source = sys.argv[2] if len(sys.argv) > 2 else "out/mono_test/ref_mono_full.mp4"
mono = (sys.argv[3] if len(sys.argv) > 3 else "mono") == "mono"
rings = ["R0C3", "R2C12", "R2C0", "R2C1", "R3C1"]
store = ConfigStore("config")
st = store.load_station("ST01")
rp = store.load_recipe("RP01")
calib = store.load_calibration(st.calibration_id)
pipe = ScopePipeline(PipelineConfig(
    video=source, source=source, roi_data=calib.to_roi_dict(),
    detector_params=rp.detector_params(), step_plan=compile_plan(rp),
    ref_time=calib.reference_time, warmup_frames=int(rp.runtime.warmup_frames),
    stride=1, mono=mono))
pipe.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
for i in range(int(t_end * pipe.fps) + 1):
    ok, frame = pipe.cap.read()
    if not ok:
        break
    pipe.tracker.update(frame)
    pipe.process(frame, pipe.tracker.frame_to_ref_matrix(), i / pipe.fps)
out_dir = f"out/mono_test/weld_base_{'mono' if mono else 'color'}"
os.makedirs(out_dir, exist_ok=True)
for k, ring in enumerate(pipe.roi.rings):
    if ring.name not in rings:
        continue
    base = pipe.weld._base[k]
    if not base:
        print(ring.name, "no baseline")
        continue
    b = base.get("base")
    if b is not None:
        b = cv2.resize(np.clip(b, 0, 255).astype("uint8"), (240, 240),
                       interpolation=cv2.INTER_NEAREST)
        cv2.putText(b, f"{ring.name} base", (3, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, 255, 1)
        cv2.imwrite(os.path.join(out_dir, f"{ring.name}_base.png"), b)
    print(ring.name, "base_frames", base.get("base_frames"),
          "pad_ratio", round(float(base.get("pad_ratio", 0)), 3))
print("saved", out_dir)

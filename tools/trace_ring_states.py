"""跟踪指定焊环的状态变化，保存 55~85s patch。"""
import os
import sys

import cv2

sys.path.insert(0, ".")
from scope.config import ConfigStore, compile_plan  # noqa: E402
from scope.pipeline import PipelineConfig, ScopePipeline  # noqa: E402

rings = sys.argv[1].split(",") if len(sys.argv) > 1 else ["R0C3", "R2C12"]
source = sys.argv[2] if len(sys.argv) > 2 else "out/mono_test/ref_mono_full.mp4"
mono = (sys.argv[3] if len(sys.argv) > 3 else "mono") == "mono"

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
out_dir = f"out/mono_test/ring_trace_{'mono' if mono else 'color'}"
os.makedirs(out_dir, exist_ok=True)
last = {}
max_line = {r: 0.0 for r in rings}
saved = set()

for i in range(int(88 * pipe.fps)):
    ok, frame = pipe.cap.read()
    if not ok:
        break
    pipe.tracker.update(frame)
    m = pipe.tracker.frame_to_ref_matrix()
    t = i / pipe.fps
    rect, *_ = pipe.process(frame, m, t)
    for s in pipe.weld.states:
        if s.name not in rings:
            continue
        max_line[s.name] = max(max_line[s.name], s.line_ratio)
        key = (s.state, s.marked, s.backfill)
        if last.get(s.name) != key:
            print(f"{t:5.1f}s {s.name:6s} state={s.state:9s} marked={int(s.marked)} "
                  f"line={s.line_ratio:.4f} dark={s.dark_ratio:.3f} "
                  f"contact={int(s.contact)} backfill={int(s.backfill)}")
            last[s.name] = key
    if 54.0 <= t <= 86.0 and int(t) % 2 == 0 and (int(t),) not in saved:
        saved.add((int(t),))
        for ring in pipe.roi.rings:
            if ring.name not in rings:
                continue
            x, y, w, h = ring.rect_in(pipe.roi.H_board)
            pad = 12
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(rect.shape[1], x + w + pad), min(rect.shape[0], y + h + pad)
            patch = rect[y0:y1, x0:x1]
            if patch.size:
                patch = cv2.resize(patch, (200, 200), interpolation=cv2.INTER_NEAREST)
                cv2.putText(patch, f"{ring.name} {t:.0f}s", (3, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                cv2.imwrite(os.path.join(out_dir, f"{ring.name}_{t:05.1f}.png"), patch)

print("max_line", max_line)
print("saved", out_dir)

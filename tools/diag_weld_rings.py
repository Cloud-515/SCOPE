"""诊断焊环：跑到指定时刻，打印每个环的 state/证据，并保存可疑环 patch。

用法：python tools/diag_weld_rings.py [秒] [color|mono]
"""
import os
import sys

import cv2

sys.path.insert(0, ".")
from scope.config import ConfigStore, compile_plan  # noqa: E402
from scope.pipeline import PipelineConfig, ScopePipeline  # noqa: E402

t_end = float(sys.argv[1]) if len(sys.argv) > 1 else 57.5
mode = sys.argv[2] if len(sys.argv) > 2 else "mono"
mono = mode == "mono"
source = sys.argv[3] if len(sys.argv) > 3 else "参考视频.mp4"

store = ConfigStore("config")
st = store.load_station("ST01")
rp = store.load_recipe("RP01")
calib = store.load_calibration(st.calibration_id)
cfg = PipelineConfig(
    video=source, source=source,
    roi_data=calib.to_roi_dict(), detector_params=rp.detector_params(),
    step_plan=compile_plan(rp), ref_time=calib.reference_time,
    warmup_frames=int(rp.runtime.warmup_frames), stride=1, mono=mono,
)
pipe = ScopePipeline(cfg)
pipe.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
out_dir = f"out/mono_test/weld_diag_{mode}"
os.makedirs(out_dir, exist_ok=True)
suspect = {"R0C3", "R2C12", "R3C1"}

for i in range(int(t_end * pipe.fps) + 1):
    ok, frame = pipe.cap.read()
    if not ok:
        break
    pipe.tracker.update(frame)
    m = pipe.tracker.frame_to_ref_matrix()
    t = i / pipe.fps
    rect, _cst, _est, _rst, _state, _vac = pipe.process(frame, m, t)
    if abs(t - t_end) < 1.0 / pipe.fps:
        print(f"t={t:.1f}s mode={mode}")
        for s in pipe.weld.states:
            if s.name in suspect or not s.marked:
                ring = next((r for r in pipe.roi.rings if r.name == s.name), None)
                pos = ""
                if ring is not None:
                    c = ring.quad.mean(axis=0)
                    p = pipe.tracker.ref_points_to_frame([tuple(c)])[0]
                    pos = f" xy=({p[0]:.0f},{p[1]:.0f})"
                print(f"  {s.name} row={s.row} col={s.col} state={s.state:7s} "
                      f"marked={int(s.marked)} line={s.line_ratio:.4f} dark={s.dark_ratio:.3f} "
                      f"contact={int(s.contact)} glare={s.glare:.2f} backfill={int(s.backfill)}{pos}")
    # 可疑环在 35~58s 之间每 2s 存一张 patch
    if int(t * 10) % 20 == 0 and 35.0 <= t <= t_end:
        for ring in pipe.roi.rings:
            if ring.name not in suspect:
                continue
            x, y, w, h = ring.rect_in(pipe.roi.H_board)
            pad = 12
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(rect.shape[1], x + w + pad), min(rect.shape[0], y + h + pad)
            patch = rect[y0:y1, x0:x1]
            if patch.size:
                patch = cv2.resize(patch, (160, 160), interpolation=cv2.INTER_NEAREST)
                cv2.putText(patch, f"{ring.name} {t:.0f}s", (3, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
                cv2.imwrite(os.path.join(out_dir, f"{ring.name}_{t:05.1f}.png"), patch)
print("saved", out_dir)

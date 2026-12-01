"""用参考视频跑一小段，验证 plan 驱动的流水线能正常推进。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from scope.config import ConfigStore, compile_plan
from scope.pipeline import PipelineConfig, ScopePipeline


def main(frames: int = 600) -> None:
    store = ConfigStore("config")
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration(station.calibration_id)
    plan = compile_plan(recipe)
    print("plan", [(p.seq, p.id, p.detector, p.gate.mode, p.gate.after)
                   for p in plan])
    cfg = PipelineConfig(
        video=station.camera.fallback_file,
        source=station.camera.fallback_file,
        roi_data=calib.to_roi_dict(),
        detector_params=recipe.detector_params(),
        step_plan=plan,
        ref_time=calib.reference_time,
        warmup_frames=int(recipe.runtime.warmup_frames),
        stride=1,
    )
    pipe = ScopePipeline(cfg)
    start = pipe.ref_frame_index
    pipe.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in range(frames):
        ok, frame = pipe.cap.read()
        if not ok:
            print("video ended")
            break
        pipe.tracker.update(frame)
        m = pipe.tracker.frame_to_ref_matrix()
        t = (start + i) / max(1.0, pipe.fps)
        _rect, _cst, _est, _rst, state, vac = pipe.process(frame, m, t)
        if i % 10 == 0:
            print(f"t={t:5.1f}s current={state.current}",
                  [(r["id"], r["status"], round(float(r["progress"]), 2),
                    "L" if r["late"] else "") for r in state.rows],
                  f"finished={state.finished} vac={vac:.2f}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    main(n)

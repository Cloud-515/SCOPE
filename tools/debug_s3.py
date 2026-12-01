"""调试彩色 s3 关卡：手部位置与关卡进度。"""
import sys

import cv2

sys.path.insert(0, ".")
from scope.config import ConfigStore, compile_plan  # noqa: E402
from scope.pipeline import PipelineConfig, ScopePipeline  # noqa: E402

store = ConfigStore("config")
st = store.load_station("ST01")
rp = store.load_recipe("RP01")
calib = store.load_calibration(st.calibration_id)
cfg = PipelineConfig(
    video="参考视频.mp4", source="参考视频.mp4",
    roi_data=calib.to_roi_dict(), detector_params=rp.detector_params(),
    step_plan=compile_plan(rp), ref_time=calib.reference_time,
    warmup_frames=int(rp.runtime.warmup_frames), stride=1, mono=False,
)
pipe = ScopePipeline(cfg)
pipe.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
for i in range(int(55 * pipe.fps)):
    ok, frame = pipe.cap.read()
    if not ok:
        break
    pipe.tracker.update(frame)
    m = pipe.tracker.frame_to_ref_matrix()
    t = i / pipe.fps
    _rect, _cst, _est, _rst, state, vac = pipe.process(frame, m, t)
    if i % 60 == 0:
        s3 = state.steps.get("s3")
        hands = getattr(pipe.hand_target, "positions", [])
        print(f"t={t:5.1f} current={state.current} s3={None if s3 is None else (s3.status, round(s3.progress,2), s3.detail)} "
              f"hands={[(round(x),round(y)) for x,y in hands]} info={getattr(pipe.hand_target,'last_info','')}")

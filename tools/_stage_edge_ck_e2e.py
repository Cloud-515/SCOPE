"""5 步 plan 冒烟：验证塑料尺关卡步骤能被生产管线驱动（不依赖 s2 完成）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.config.store import ConfigStore
from SCOPE_App.app.services.engine import EnginePipeline


def main():
    store = ConfigStore("config")
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    for st in recipe.steps:
        if st.id == "s1":
            st.complete.need = 2
        elif st.id == "s2":
            st.complete.need = 0.40
        elif st.id == "s3":
            st.gate.mode = "at_start"     # 只为本测试绕过 s2
    eng = EnginePipeline(station, recipe, calib)
    eng.seek(eng.start_index())
    idx = eng.start_index()
    end = int(60.0 * eng.pipe.fps)
    n = 0
    while idx < end:
        ok, frame = eng.read()
        if not ok:
            break
        eng.track(frame)
        det = eng.detect(frame, idx / eng.pipe.fps)
        if n % 30 == 0:
            ck = eng.pipe.edge_ck.states
            print("t=%5.1f ck=%s hand=%s seq=%s" % (
                idx / eng.pipe.fps,
                [round(s.progress, 2) for s in ck],
                getattr(eng.pipe.hand_target, "last_info", "-"),
                eng.pipe.seq.snapshot().current_name))
        idx += 1
        n += 1
    print("final ck", [round(s.progress, 2) for s in eng.pipe.edge_ck.states],
          [s.done for s in eng.pipe.edge_ck.states])
    import numpy as np
    for i in range(len(eng.pipe.edge_ck.states)):
        print("edge", i, "passed", np.where(eng.pipe.edge_ck._passed[i])[0].tolist(),
              "layout", [round(v, 1) for v in eng.pipe.edge_ck._layout(
                  i, eng.pipe.tracker.scale)])
    print("last hands", getattr(eng.pipe.hand_target, "positions", None))


if __name__ == "__main__":
    main()

"""主程序集成冒烟：用 ST01/RP01/CL01 构造 EnginePipeline，跑一帧 detect/render。"""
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
    eng = EnginePipeline(station, recipe, calib)
    print("engine built", eng.source_desc, "ref", eng.pipe.ref_frame_index)
    ok, frame = eng.read()
    assert ok
    eng.track(frame)
    det = eng.detect(frame, eng.pipe.ref_frame_index / eng.pipe.fps)
    print("detect ok: rect", det["rect"].shape,
          "rings", len(det["rings"]), "marked", sum(1 for r in det["rings"] if r.marked),
          "vac", round(det["vac_cov"], 3))
    out = eng.render(frame, det, fps=15.0)
    print("render ok", out.shape)
    # 再跑 5 帧，确认没有异常
    for _ in range(5):
        ok, f = eng.read()
        if not ok:
            break
        eng.track(f)
        d = eng.detect(f, 0.0)
        eng.render(f, d, fps=15.0)
    print("5-frame loop ok")


if __name__ == "__main__":
    main()

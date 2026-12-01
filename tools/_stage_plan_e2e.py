"""主程序 plan 路径端到端：放宽 s1/s2 完成条件，验证 s3→s4 解锁与吸尘作用点。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.config.store import ConfigStore
from SCOPE_App.app.services.engine import EnginePipeline

VIDEO = "参考视频.mp4"


def main():
    store = ConfigStore("config")
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    # 参考视频里 s1 只拆了 2 个角、s2 一条边 42%；放宽到能推进，
    # 只为验证 5 步顺序与 s4/s5，不代表生产阈值。
    for st in recipe.steps:
        if st.id == "s1":
            st.complete.need = 2
        elif st.id == "s2":
            st.complete.mode = "threshold"
            st.complete.need = 0.0
        elif st.id == "s3":
            st.complete.need = 0.9
    eng = EnginePipeline(station, recipe, calib)
    eng.seek(eng.start_index())
    idx = eng.start_index()
    end = int(88.0 * eng.pipe.fps)
    n = 0
    last_step = None
    while idx < end:
        ok, frame = eng.read()
        if not ok:
            break
        eng.track(frame)
        det = eng.detect(frame, idx / eng.pipe.fps)
        seq = eng.pipe.seq.snapshot()
        cur = seq.current_name or "全部完成"
        if cur != last_step:
            print("t=%5.1f  current -> %s" % (idx / eng.pipe.fps, cur))
            last_step = cur
        if n % 60 == 0:
            print("  t=%5.1f weld=%2d/52 vac=%.1f%% active=%s tip=%s" % (
                idx / eng.pipe.fps, eng.pipe.weld.marked_count,
                det["vac_cov"] * 100, eng.pipe._vac_active, eng.pipe.vacuum.tip))
        idx += 1
        n += 1
    print("done, weld final", eng.pipe.weld.marked_count,
          "vac final", round(eng.pipe.vacuum.coverage * 100, 1), "%")


if __name__ == "__main__":
    main()

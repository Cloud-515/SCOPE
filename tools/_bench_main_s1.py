"""主页 s1 阶段单帧耗时（不含 HUD），确认焊环非激活时不再逐环差分。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.config.store import ConfigStore
from SCOPE_App.app.services.engine import EnginePipeline


def main():
    store = ConfigStore("config")
    eng = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                         store.load_calibration("CL01"))
    eng.seek(eng.start_index())
    idx = eng.start_index()
    # 先跑 25 帧建焊环基线
    for _ in range(25):
        ok, f = eng.read()
        if not ok:
            return
        eng.track(f)
        eng.detect(f, idx / eng.pipe.fps)
        idx += 1
    t0 = time.perf_counter()
    n = 40
    for _ in range(n):
        ok, f = eng.read()
        if not ok:
            break
        eng.track(f)
        eng.detect(f, idx / eng.pipe.fps)
        idx += 1
    dt = (time.perf_counter() - t0) / n * 1000
    print("s1 detect+track avg %.1f ms/frame -> %.1f FPS (no HUD)" % (dt, 1000 / dt))


if __name__ == "__main__":
    main()

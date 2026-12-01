"""主检测停止后立刻开配置台试跑的线程生命周期冒烟。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication

from scope.config.store import ConfigStore
from scope.studio_core import StudioConfig
from SCOPE_App.app.services.engine import DetectEngine
from SCOPE_App.app.services.studio_run import StudioRunWorker


def main():
    app = QApplication([])
    store = ConfigStore("config")
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")

    eng = DetectEngine(station, recipe, calib)
    eng.start()
    time.sleep(3.0)
    eng.stop()
    ok = eng.wait(5000)
    print("detect stopped", ok, "finished", eng.isFinished())
    eng.deleteLater()

    cfg = StudioConfig.load("config/studio.json")
    w = StudioRunWorker(cfg, "参考视频.mp4")
    w.start()
    time.sleep(3.0)
    snap = w.slot.take()
    print("studio frame", None if snap is None else snap["bgr"].shape)
    w.stop()
    ok2 = w.wait(5000)
    print("studio stopped", ok2, "finished", w.isFinished())


if __name__ == "__main__":
    main()

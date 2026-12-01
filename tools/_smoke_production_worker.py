"""生产配方试跑 worker 冒烟：起线程读几帧，取快照，停止。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication

from scope.config.store import ConfigStore
from SCOPE_App.app.services.engine import EnginePipeline
from SCOPE_App.app.services.studio_run import ProductionRunWorker


def main():
    app = QApplication([])
    store = ConfigStore("config")
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    eng = EnginePipeline(station, recipe, calib)
    w = ProductionRunWorker(eng)
    w.start()
    time.sleep(4.0)
    snap = w.slot.take()
    print("snapshot", None if snap is None else (snap["bgr"].shape, snap["mode"], snap["t"]))
    w.stop()
    w.wait(5000)
    print("exit", w.isFinished())


if __name__ == "__main__":
    main()

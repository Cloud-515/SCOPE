"""双文件源多视角冒烟：同一视频当 CAM1/CAM2，验证据流/融合/快照。

不写真实配置；只验证运行时链路能起来、两路都有画面、全局工步状态在推进。
用法::
    python tools/smoke_multi_view.py [--video 参考视频.mp4] [--seconds 4]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication

from scope.config import CameraConfig, ConfigStore
from app.services.engine import DetectEngine


def build_station(store: ConfigStore, video: str):
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    if calib.view("CAM2") is None:
        calib.add_view("CAM2", "侧视", copy_from="CAM1")
    base = station.camera
    station.cameras = [
        CameraConfig(id="CAM1", name="俯视", role="primary", source="file",
                     fallback_file=video, width=base.width, height=base.height,
                     fps=base.fps),
        CameraConfig(id="CAM2", name="侧视", role="detail", source="file",
                     fallback_file=video, width=base.width, height=base.height,
                     fps=base.fps),
    ]
    station.sync_primary_camera()
    # 让 CAM2 在开工时就有活：第一步两路都看，any 融合。
    if recipe.steps:
        recipe.steps[0].views = ["CAM1", "CAM2"]
        recipe.steps[0].fusion = "any"
    return station, recipe, calib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="参考视频.mp4")
    ap.add_argument("--seconds", type=float, default=4.0)
    args = ap.parse_args()
    video = str((ROOT / args.video) if not Path(args.video).is_absolute()
                else Path(args.video))
    if not Path(video).exists():
        print("video not found", video)
        return 1

    app = QCoreApplication(sys.argv[:1])
    store = ConfigStore(ROOT / "config")
    station, recipe, calib = build_station(store, video)
    eng = DetectEngine(station, recipe, calib)
    eng.start()

    deadline = time.time() + args.seconds
    snap = None
    while time.time() < deadline and snap is None:
        time.sleep(0.1)
        snap = eng.slot.take()
    ok = True
    if snap is None:
        print("FAIL: no snapshot")
        ok = False
    else:
        ids = [v.id for v in snap.views]
        print("snapshot views", ids, "steps", len(snap.steps),
              "fps", round(float(snap.fps), 1))
        if ids != ["CAM1", "CAM2"]:
            print("FAIL: expected CAM1/CAM2, got", ids)
            ok = False
        for v in snap.views:
            if v.canvas is None:
                print("FAIL: view canvas missing", v.id)
                ok = False
            print("  view", v.id, "canvas", None if v.canvas is None
                  else v.canvas.shape, "track_ok", v.track_ok)
        if snap.canvas is None:
            print("FAIL: primary canvas missing")
            ok = False
        if not snap.steps:
            print("FAIL: no fused steps")
            ok = False

    eng.stop()
    stopped = eng.wait(8000)
    print("stopped", stopped, "finished", eng.isFinished())
    if not stopped:
        ok = False
    print("smoke_multi_view", "OK" if ok else "FAILED")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

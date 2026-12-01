"""流向分件端到端烟测：合成两件产品经过检测窗，引擎应产生 2 条独立记录。

不写正式记录目录：只连 cycleDone/cycleAborted 收集 summary。
运行：python tools/smoke_flow_engine.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication

from scope.config import ConfigStore  # noqa: F401  (确保配置层可导入)
from scope.config.schema import (Calibration, CalibrationView, CameraConfig,
                                 CompleteRule, GateRule, Recipe, RoiGroup,
                                 RoiQuad, RuntimeConfig, Station, StepDef)
from app.services.engine import DetectEngine

W, H = 640, 360
WIN = (100, 80, 400, 200)
BG = 90
PRODUCT_W, PRODUCT_H = 160, 100
FPS = 15.0
SECONDS = 12.0


def make_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (W, H))
    assert writer.isOpened(), "video writer open failed"
    total = int(FPS * SECONDS)
    for i in range(total):
        frame = np.full((H, W, 3), BG, dtype=np.uint8)
        # 两件产品：第 1s 进入，第 4s 离开；第 6s 第二件进入，第 9s 离开
        for start, end in ((15, 45), (75, 105)):
            if start <= i < end:
                k = (i - start) / max(1, end - start)
                x = int(round(-PRODUCT_W + (WIN[2] + 2 * PRODUCT_W) * k))
                cv2.rectangle(frame, (x, 130), (x + PRODUCT_W, 130 + PRODUCT_H),
                              (235, 235, 235), -1)
        writer.write(frame)
    writer.release()


def make_station(video: Path) -> Station:
    cam = CameraConfig(id="CAM1", name="主视角", source="file",
                       fallback_file=str(video), width=W, height=H, fps=FPS)
    return Station(id="STFLOW", name="流向烟测", camera=cam,
                   cameras=[cam], calibration_id="CLFLOW", recipe_id="RPFLOW")


def make_recipe() -> Recipe:
    step = StepDef(
        id="s1", name="烟测工步", action="烟测工步",
        detector="dust_coverage", roi_refs=[],
        gate=GateRule(mode="at_start"),
        complete=CompleteRule(mode="coverage", need=0.9),
        timeout_s=60.0)
    return Recipe(id="RPFLOW", name="流向烟测配方", steps=[step],
                  runtime=RuntimeConfig(stride=1, warmup_frames=2))


def make_calib() -> Calibration:
    x, y, w, h = WIN
    main = RoiGroup(name="main_board", kind="plane", rois=[
        RoiQuad(name="board", quad=[[x, y], [x + w, y],
                                    [x + w, y + h], [x, y + h]])])
    view = CalibrationView(camera_id="CAM1", name="主视角",
                           frame_size=(W, H), rectified_size=(w, h),
                           groups=[main])
    return Calibration(id="CLFLOW", name="流向烟测标定", views=[view])


def main() -> int:
    app = QCoreApplication(sys.argv[:1])
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        video = td / "flow.mp4"
        make_video(video)
        ref = td / "flow_ref.png"
        ok, buf = cv2.imencode(".png", np.full((WIN[3], WIN[2], 3), BG,
                                               dtype=np.uint8))
        assert ok
        buf.tofile(str(ref))

        station = make_station(video)
        recipe = make_recipe()
        calib = make_calib()
        app_cfg = {
            "cycle": {
                "mode": "flow", "present_frames": 2, "absent_frames": 4,
                "flow": {
                    "direction": "ltr", "dir_check": "strict",
                    "min_travel_px": 20.0, "angle_tol_deg": 45.0,
                    "arrive_mode": "inside", "arrive_area_ratio": 0.12,
                    "min_area_ratio": 0.02, "contain_margin_px": 4.0,
                    "window_pad_pct": 0.0,
                    "window": [WIN[0] / W, WIN[1] / H,
                               WIN[2] / W, WIN[3] / H],
                    "ref": str(ref), "diff_threshold": 12.0,
                    "proc_scale": 0.75, "arrive_timeout_s": 10.0,
                    "exit_timeout_s": 10.0, "double_feed_ratio": 0.1,
                    "show_overlay": False,
                },
            },
            "output": {"record": False, "clip": {"enabled": False}},
            "live": {"overlay": {}},
            "multi_view": {},
        }
        eng = DetectEngine(station, recipe, calib, app_cfg=app_cfg)
        summaries: list[dict] = []
        eng.cycleDone.connect(lambda s: summaries.append(dict(s)))
        eng.cycleAborted.connect(lambda s: summaries.append(dict(s)))
        eng.start()
        deadline = time.time() + 90.0
        while eng.isRunning() and time.time() < deadline:
            app.processEvents()
            time.sleep(0.05)
        if eng.isRunning():
            eng.stop()
            eng.wait(5000)
        app.processEvents()
        print(f"summaries={len(summaries)}")
        for s in summaries:
            print(" ", s.get("result"), s.get("detail"),
                  "flow.arrive=", (s.get("flow") or {}).get("arrive_t"),
                  "flow.depart=", (s.get("flow") or {}).get("depart_t"))
        assert len(summaries) == 2, f"expect 2 cycles, got {len(summaries)}"
        ids = {s.get("id") for s in summaries}
        assert len(ids) == 2, ids
        for s in summaries:
            flow = s.get("flow") or {}
            assert flow.get("arrive_t") is not None, s
            assert flow.get("depart_t") is not None, s
        print("flow engine smoke OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

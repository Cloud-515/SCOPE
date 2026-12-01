"""一次性冒烟：DetectEngine 打开缩略图，跑 25s，确认文件与记录字段。"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))

from PySide6.QtCore import QCoreApplication, QTimer  # noqa: E402

from app.services.engine import DetectEngine  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402


def main() -> int:
    store = ConfigStore(str(ROOT / "config"))
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    cfg = store.load_app()
    cfg.setdefault("records", {})["thumbnails"] = {
        "enabled": True, "step_px": 200, "quality": 80,
        "max_per_cycle": 40, "ng_full_frame": True,
    }
    cfg.setdefault("output", {}).setdefault("clip", {})["enabled"] = False
    out = ROOT / "out" / "thumb_smoke"
    shutil.rmtree(out, ignore_errors=True)
    app = QCoreApplication([])
    engine = DetectEngine(station, recipe, calib, cfg, clip_root=out)
    engine.ready.connect(lambda d: print("READY", d.get("size")))
    engine.failed.connect(lambda s: (print("FAILED", s), app.quit()))
    engine.alarmEvent.connect(
        lambda e: print("ALARM", e.get("kind"), e.get("text")))
    engine.finishedCycle.connect(lambda d: (print("FINISHED", d), app.quit()))
    engine.start()
    QTimer.singleShot(25000, engine.stop)
    QTimer.singleShot(35000, app.quit)
    app.exec()
    engine.wait(5000)
    print("STEP_THUMBS", engine._step_thumbs)
    files = sorted(out.rglob("*.jpg"))
    print("FILES", len(files))
    total = 0
    for path in files:
        size = path.stat().st_size
        total += size
        print(f"  {path.relative_to(out)}  {size} B")
    print("TOTAL", total, "B")
    return 0 if files else 1


if __name__ == "__main__":
    raise SystemExit(main())

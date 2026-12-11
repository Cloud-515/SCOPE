"""验证引擎主循环异常时仍走 failed/finishedCycle 收尾（不需要相机）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication  # noqa: E402

from scope.config import ConfigStore, compile_plan  # noqa: E402
from scope.sequence import SequenceFsm  # noqa: E402
from app.services.engine import DetectEngine  # noqa: E402


def main() -> int:
    app = QCoreApplication([])
    store = ConfigStore(ROOT / "config")
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    assert station and recipe and calib
    engine = DetectEngine(station, recipe, calib, store.load_app())
    engine.set_records_identity("张三", "白班", "E001", "day")
    engine._begin_cycle_record(0.0)
    engine._cycle_active = True
    assert engine._cycle_operator == "张三"
    assert engine._cycle_operator_id == "E001"
    assert engine._cycle_shift == "白班"
    assert engine._cycle_shift_id == "day"
    ident = engine.cycle_identity()
    assert ident["operator"] == "张三" and ident["operator_id"] == "E001"
    engine.set_records_identity("李四", "夜班", "E002", "night")
    assert engine._cycle_operator == "张三", "当前轮不应被中途改掉"
    assert engine.cycle_identity()["operator"] == "张三"
    seq = SequenceFsm(compile_plan(recipe))
    assert seq.confirm("s1", "遮挡补确认", "张三", 1.0, "白班",
                       operator_id="E001", shift_id="day",
                       reason_code="occluded")
    assert seq.steps["s1"].manual_shift == "白班"
    assert seq.steps["s1"].manual_by_id == "E001"
    assert seq.steps["s1"].manual_reason_code == "occluded"
    print("  operator/shift stamping OK")
    failed, finished = [], []
    engine.failed.connect(failed.append)
    engine.finishedCycle.connect(finished.append)

    def boom() -> None:
        raise RuntimeError("boom")

    engine._run_loop = boom
    engine.run()
    app.processEvents()
    assert failed and "检测线程异常" in failed[0], failed
    assert finished and finished[0]["frames"] == 0, finished
    assert engine._run_finalized is True
    print("test_engine_cleanup OK", failed[0], finished[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

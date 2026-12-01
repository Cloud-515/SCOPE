"""设置页 flow 参数保存/载入回归（离屏 Qt，不启动检测）。"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from scope.config import ConfigStore
from app.pages.settings import SettingsPage
from app.services.events import EventBus
from app.services.records import RecordStore


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="scope_flow_settings_"))
    shutil.copytree(ROOT / "config", tmp / "config")
    os.chdir(tmp)
    app = QApplication([])                       # noqa: F841
    store = ConfigStore(tmp / "config")
    events = EventBus(tmp / "logs")
    records = RecordStore(tmp / "data" / "records")
    page = SettingsPage(store, records, events)

    idx = page.cb_cycle_mode.findData("flow")
    assert idx >= 0
    page.cb_cycle_mode.setCurrentIndex(idx)
    page.cb_flow_dir.setCurrentIndex(page.cb_flow_dir.findData("rtl"))
    page.cb_flow_check.setCurrentIndex(page.cb_flow_check.findData("warn"))
    page.cb_flow_arrive.setCurrentIndex(page.cb_flow_arrive.findData("settle"))
    page.sp_flow_hold.setValue(1.5)
    page.sp_flow_angle.setValue(40)
    page.sp_flow_travel.setValue(55)
    page.sp_flow_area.setValue(0.6)
    page.sp_flow_pad.setValue(20)
    page.sp_flow_arrive_timeout.setValue(45)
    page.sp_flow_exit_timeout.setValue(90)
    page.set_flow_ref("config/empty_refs/ST01_flow.png",
                      [0.1, 0.2, 0.3, 0.4])
    cfg = page._collect()
    flow = cfg["cycle"]["flow"]
    assert cfg["cycle"]["mode"] == "flow", cfg["cycle"]["mode"]
    assert flow["direction"] == "rtl"
    assert flow["dir_check"] == "warn"
    assert flow["arrive_mode"] == "settle"
    assert abs(flow["arrive_hold_s"] - 1.5) < 1e-6
    assert flow["angle_tol_deg"] == 40
    assert flow["min_travel_px"] == 55
    assert abs(flow["arrive_area_ratio"] - 0.6) < 1e-6
    assert flow["window_pad_pct"] == 20
    assert flow["ref"] == "config/empty_refs/ST01_flow.png"
    assert flow["window"] == [0.1, 0.2, 0.3, 0.4]
    assert page.save()
    saved = store.load_app()["cycle"]
    assert saved["mode"] == "flow" and saved["flow"]["direction"] == "rtl"
    page._restore_flow_window()
    assert page._collect()["cycle"]["flow"]["window"] == []
    print("settings flow save/load OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

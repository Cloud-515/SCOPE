"""坏 JSON 逐文件恢复：一个坏工位/配方不应拖垮启动。"""
from __future__ import annotations

import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app.services.events import EventBus  # noqa: E402
from app.services.records import RecordStore  # noqa: E402
from scope.config import ConfigStore  # noqa: E402


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="scope_bad_json_"))
    shutil.copytree(ROOT / "config", tmp / "config")
    (tmp / "config" / "stations" / "BAD.json").write_text(
        "{ not json", encoding="utf-8")
    (tmp / "config" / "recipes" / "BAD.json").write_text(
        "not json", encoding="utf-8")

    store = ConfigStore(tmp / "config")
    stations = store.list_stations()
    recipes = store.list_recipes(include_archived=True)
    calibs = store.list_calibrations()
    assert any(s.id == "ST01" for s in stations), [s.id for s in stations]
    assert any(r.id == "RP01" for r in recipes), [r.id for r in recipes]
    assert any(c.id == "CL01" for c in calibs), [c.id for c in calibs]
    assert store.load_station("BAD") is None
    assert store.load_recipe("BAD") is None
    assert len(store.load_errors) >= 2, store.load_errors
    print("  list_* skips bad JSON, valid configs remain")

    from PySide6.QtWidgets import QApplication
    import app.main_window as mw
    from app.main_window import MainWindow

    app = QApplication([])
    mw.RecordStore = lambda: RecordStore(tmp / "records")
    mw.EventBus = lambda: EventBus(tmp / "logs")
    window = MainWindow(store, store.load_app(), autostart=False)
    app.processEvents()
    try:
        assert window.station is not None and window.station.id == "ST01"
        texts = [str(e.get("text") or "") for e in window.events.recent(limit=20)]
        assert any("配置读取失败" in t for t in texts), texts
        print("  MainWindow starts with valid station, bad files logged")
    finally:
        window._ui_timer.stop()
        window._reload_timer.stop()
        window._confirm_page_discards = lambda: True
        window.close()
        app.processEvents()
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_config_recovery OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

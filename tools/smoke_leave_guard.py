"""离屏回归：切页未保存提示 + 保存/还原钩子 + 滚轮保护。

用法::

    python tools/smoke_leave_guard.py

不碰真实 config/data/logs：复制一份 config 到临时目录，记录/日志也走临时目录。
"""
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

from PySide6.QtCore import QDate, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import (QApplication, QComboBox, QDateEdit,  # noqa: E402
                               QLabel, QMessageBox, QScrollArea, QSpinBox,
                               QVBoxLayout, QWidget)

# 离屏冒烟不允许模态框卡住：校验提示/覆盖确认一律按“是”
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.Ok)
QMessageBox.critical = staticmethod(lambda *a, **k: QMessageBox.Ok)
QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.Ok)

from app.pages.records import RecordsPage  # noqa: E402
from app.pages.recipe import RecipePage  # noqa: E402
from app.pages.settings import SettingsPage  # noqa: E402
from app.pages.station import StationPage  # noqa: E402
from app.services.events import EventBus  # noqa: E402
from app.services.records import CycleRecorder, RecordStore  # noqa: E402
from app.widgets.wheel_guard import install_wheel_guard  # noqa: E402
from scope.config import CameraConfig, ConfigStore  # noqa: E402


def wheel_event(widget: QWidget, dy: int = -120) -> QWheelEvent:
    pos = QPointF(widget.rect().center())
    return QWheelEvent(pos, QPointF(widget.mapToGlobal(widget.rect().center())),
                       QPoint(), QPoint(0, dy), Qt.NoButton, Qt.NoModifier,
                       Qt.NoScrollPhase, False)


def test_wheel_guard(app: QApplication) -> None:
    guard = install_wheel_guard(app)
    area = QScrollArea()
    host = QWidget()
    lay = QVBoxLayout(host)
    combo = QComboBox()
    combo.addItems(["A", "B", "C"])
    spin = QSpinBox()
    spin.setRange(0, 100)
    spin.setValue(10)
    date = QDateEdit()
    lay.addWidget(combo)
    lay.addWidget(spin)
    lay.addWidget(date)
    for i in range(30):
        lay.addWidget(QLabel(f"filler {i}"))
    area.setWidget(host)
    area.setWidgetResizable(True)
    area.resize(320, 220)
    area.show()
    app.processEvents()
    bar = area.verticalScrollBar()
    assert bar.maximum() > 0, "滚动区没有可滚动内容"

    old_date = date.date()
    for name, widget, check in (
            ("combo", combo, lambda: combo.currentIndex() == 0),
            ("spin", spin, lambda: spin.value() == 10),
            ("date", date, lambda: date.date() == old_date)):
        bar.setValue(0)
        QApplication.sendEvent(widget, wheel_event(widget))
        app.processEvents()
        assert check(), f"{name} 被滚轮改值"
        assert bar.value() > 0, f"{name} 滚轮没有滚动页面"
        print(f"  wheel {name}: value kept, page scrolled")

    # 普通控件上的滚轮不由 guard 拦截（真实环境由 Qt 默认滚动）
    assert not guard.eventFilter(host, wheel_event(host)), \
        "普通区域滚轮被 guard 拦截"
    print("  wheel normal area: passed through")
    area.close()


def test_pages(app: QApplication, tmp: Path) -> ConfigStore:
    store = ConfigStore(tmp / "config")
    records = RecordStore(tmp / "records")
    events = EventBus(tmp / "logs")

    # 设置页：保存 / 还原
    settings = SettingsPage(store, records, events, stop_engine=lambda: None)
    old_op = settings.ed_operator.text()
    settings.ed_operator.setText("smoke_operator")
    assert settings.has_unsaved()
    assert settings.save_pending()
    assert store.load_app()["records"]["operator"] == "smoke_operator"
    assert not settings.has_unsaved()
    settings.ed_operator.setText("discard_me")
    assert settings.revert_pending()
    assert settings.ed_operator.text() == "smoke_operator"
    assert not settings.has_unsaved()
    print("  settings save/revert OK")

    # 工位页：保存 / 还原
    station = StationPage(store, records, events,
                          app_cfg_getter=lambda: store.load_app())
    station.list.setCurrentRow(0)
    app.processEvents()
    st = station._current
    assert st is not None
    saved_name = st.name
    station.ed_name.setText(saved_name + " smoke")
    assert station.has_unsaved()
    assert station.save_pending()
    assert store.load_station(st.id).name == saved_name + " smoke"
    assert not station.has_unsaved()
    station.ed_name.setText("discard_me")
    assert station.revert_pending()
    assert station.ed_name.text() == saved_name + " smoke"
    assert not station.has_unsaved()
    print("  station save/revert OK")

    # 复制 ROI 标记 + 工位页「ROI 已重画」
    st2 = store.load_station(st.id)
    cal = store.load_calibration(st2.calibration_id)
    cal.add_view("CAM2", "侧向", copy_from=cal.view_ids()[0])
    store.save_calibration(cal)
    cams = list(st2.camera_list())
    if not any(c.id == "CAM2" for c in cams):
        cams.append(CameraConfig(id="CAM2", name="侧向", role="detail",
                                 source="file",
                                 fallback_file=st2.camera.fallback_file))
        st2.cameras = cams
        st2.sync_primary_camera()
        store.save_station(st2)
    page2 = StationPage(store, records, events,
                        app_cfg_getter=lambda: store.load_app())
    page2.list.setCurrentRow(0)
    app.processEvents()
    idx = next((i for i in range(page2.cam_list.count())
                if "CAM2" in page2.cam_list.item(i).text()), -1)
    assert idx >= 0, "工位页没有 CAM2 相机"
    page2.cam_list.setCurrentRow(idx)
    app.processEvents()
    assert page2.btn_roi_redrawn.isEnabled(), "继承 ROI 时按钮未启用"
    page2._mark_roi_redrawn()
    app.processEvents()
    cal2 = store.load_calibration(cal.id)
    assert not any(g.copied_from for g in cal2.view("CAM2").groups)
    assert not page2.btn_roi_redrawn.isEnabled()
    page2.shutdown()
    print("  station ROI redrawn marker OK")

    # 配方页：保存 / 还原
    recipe = RecipePage(store)
    assert recipe.recipe is not None
    rid = recipe.recipe.id
    saved_name = recipe.recipe.name
    recipe.ed_recipe_name.setText(saved_name + " smoke")
    recipe._on_meta_changed()
    assert recipe.has_unsaved()
    assert recipe.save_pending()
    assert store.load_recipe(rid).name == saved_name + " smoke"
    assert not recipe.has_unsaved()
    recipe.ed_recipe_name.setText("discard_me")
    recipe._on_meta_changed()
    assert recipe.revert_pending()
    assert recipe.ed_recipe_name.text() == saved_name + " smoke"
    assert not recipe.has_unsaved()

    # 顶栏切配方/关窗走的 confirm_discard：确认后必须真正还原表单
    recipe.ed_recipe_name.setText("confirm_discard_me")
    recipe._on_meta_changed()
    assert recipe.confirm_discard()
    assert recipe.ed_recipe_name.text() == saved_name + " smoke"
    assert not recipe.has_unsaved()
    print("  recipe save/revert OK")

    for page in (settings, station, recipe):
        page.shutdown()
    events.close()
    return store


def test_navigation(app: QApplication, store: ConfigStore, tmp: Path) -> None:
    import app.main_window as mw
    from app.main_window import MainWindow

    mw.RecordStore = lambda: RecordStore(tmp / "nav_records")
    mw.EventBus = lambda: EventBus(tmp / "nav_logs")
    window = MainWindow(store, store.load_app(), autostart=False)
    app.processEvents()
    try:
        idx_recipe = 1
        idx_station = 3
        window._goto_page(idx_recipe)
        assert window.pages.currentIndex() == idx_recipe
        page = window.recipe_page
        page.ed_recipe_name.setText(page.recipe.name + " nav")
        page._on_meta_changed()
        assert page.has_unsaved()

        window._ask_leave_choice = lambda label: "cancel"
        window._goto_page(idx_station)
        assert window.pages.currentIndex() == idx_recipe, "取消后不应切页"
        assert window._nav_buttons[idx_recipe].isChecked()
        assert page.has_unsaved()
        print("  nav cancel: stayed")

        window._ask_leave_choice = lambda label: "discard"
        window._goto_page(idx_station)
        assert window.pages.currentIndex() == idx_station, "不保存后应切页"
        assert not page.has_unsaved()
        print("  nav discard: switched + reverted")

        window._goto_page(idx_recipe)
        page.ed_recipe_name.setText(page.recipe.name + " nav2")
        page._on_meta_changed()
        window._ask_leave_choice = lambda label: "save"
        window._goto_page(idx_station)
        assert window.pages.currentIndex() == idx_station, "保存后应切页"
        assert not page.has_unsaved()
        assert store.load_recipe(page.recipe.id).name.endswith("nav2")
        print("  nav save: switched + saved")
    finally:
        window._ui_timer.stop()
        window._reload_timer.stop()
        window._confirm_page_discards = lambda: True   # 测试收尾不弹框
        window.close()
        app.processEvents()


def test_records_manual(app: QApplication, store, tmp: Path) -> None:
    # 1) 设置页的操作员/班次自动写进记录
    op_records = RecordStore(tmp / "op_records")
    recorder = CycleRecorder(op_records, {"records": {
        "operator": "张三", "shift": "白班"}})
    entry = recorder.save({
        "id": "20261111-100000-ST01-op01",
        "created_at": "2026-11-11T10:00:00+08:00",
        "result": "ok", "cycle_time_s": 1.0,
    })
    assert entry and entry.get("operator") == "张三", entry
    assert entry.get("shift") == "白班", entry
    locked = recorder.save({
        "id": "20261111-100000-ST01-op02",
        "created_at": "2026-11-11T10:00:00+08:00",
        "result": "ok", "cycle_time_s": 1.0,
        "operator": "", "operator_id": "", "shift": "", "shift_id": "",
    })
    assert locked and locked.get("operator") == "", locked
    print("  record operator/shift fill/lock OK")

    # 2) 追溯列表/工步详情的“人工”标记与次数
    recs = RecordStore(tmp / "ui_records")
    video_rel = "20261111/20261111-100100-ST01-man1.CAM2.mp4"
    video_path = recs.root / video_rel
    video_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.write_bytes(b"VIDEO-SELECTED")
    recs.append({
        "id": "20261111-100100-ST01-man1",
        "created_at": "2026-11-11T10:01:00+08:00",
        "station_id": "ST01", "station_name": "电池包装配工位",
        "recipe_id": "RP01", "recipe_name": "标准工序",
        "recipe_version": "1.0", "result": "ok",
        "required_done": 1, "required_total": 2,
        "steps_done": 1, "steps_total": 2, "cycle_time_s": 12.3,
        "operator": "张三", "shift": "白班",
        "manual_count": 1,
        "manual_steps": [{"id": "s1", "name": "步骤1",
                          "by": "张三", "shift": "白班",
                          "reason": "遮挡"}],
        "video_file": video_rel,
        "videos": [{"camera_id": "CAM2", "name": "侧视",
                    "file": video_rel, "status": "saved",
                    "start_s": 0.0, "end_s": 12.3}],
        "steps": [
            {"id": "s1", "name": "步骤1", "status": "ok", "progress": 1.0,
             "elapsed": 2.0, "manual": True, "manual_by": "张三",
             "manual_shift": "白班", "manual_reason": "遮挡"},
            {"id": "s2", "name": "步骤2", "status": "wait", "progress": 0.0,
             "elapsed": 0.0},
        ],
    }, [])
    page = RecordsPage(store, recs)
    page.on_show()
    page.date_from.setDate(QDate(2026, 11, 11))
    page.date_to.setDate(QDate(2026, 11, 11))
    app.processEvents()
    assert page.table.columnCount() == 9, page.table.columnCount()
    assert page.table.horizontalHeaderItem(6).text() == "人工"
    assert page.table.rowCount() == 1
    assert page.table.item(0, 6).text() == "1 次"
    assert "张三" in page.table.item(0, 8).text()
    assert "白班" in page.table.item(0, 8).text()
    page.table.selectRow(0)
    app.processEvents()
    assert page.detail_manual.text() == "1 次", page.detail_manual.text()
    assert page.steps_table.columnCount() == 7
    assert page.steps_table.horizontalHeaderItem(4).text() == "人工"
    assert page.steps_table.item(0, 4).text() == "✓"

    import app.pages.records as rp
    assert page._video_path is not None
    target = tmp / "exported_view.mp4"
    orig_dialog = rp.QFileDialog.getSaveFileName
    rp.QFileDialog.getSaveFileName = staticmethod(
        lambda *a, **k: (str(target), ""))
    try:
        page._export_clip()
    finally:
        rp.QFileDialog.getSaveFileName = orig_dialog
    assert target.read_bytes() == b"VIDEO-SELECTED"
    page.shutdown()
    print("  records manual marker/count/export OK")


def test_hot_reload(app: QApplication, store, tmp: Path) -> None:
    import app.main_window as mw
    from app.main_window import MainWindow

    if not any(st.id == "ST02" for st in store.list_stations()):
        store.duplicate_station("ST01", "ST02", "第二工位")
    mw.RecordStore = lambda: RecordStore(tmp / "hot_records")
    mw.EventBus = lambda: EventBus(tmp / "hot_logs")
    window = MainWindow(store, store.load_app(), autostart=False)
    app.processEvents()
    try:
        window.load_configs(start=False)
        window.apply_config("ST02")
        assert window.station.id == "ST02"
        calls = []
        window.stop_engine = lambda wait=False: calls.append(wait)
        before = store.load_station("ST02").recipe_id

        # 同样的配置重载：保持 ST02，不停引擎，不写绑定
        assert window.load_configs(start=False, preserve_current=True,
                                   persist_binding=False) is False
        assert window.station.id == "ST02"
        assert calls == [], calls
        assert store.load_station("ST02").recipe_id == before

        # revision/updated_at 变化但内容不变：不能停引擎
        recipe = store.load_recipe(window.recipe.id)
        store.save_recipe(recipe)
        assert window.load_configs(start=False, preserve_current=True,
                                   persist_binding=False) is False
        assert calls == [], calls

        # 真正改了配方内容：停一次，但工位/绑定保持不变
        recipe = store.load_recipe(window.recipe.id)
        recipe.name = recipe.name + "（热重载）"
        store.save_recipe(recipe)
        assert window.load_configs(start=False, preserve_current=True,
                                   persist_binding=False) is True
        assert window.station.id == "ST02"
        assert len(calls) == 1, calls
        assert store.load_station("ST02").recipe_id == before
        print("  hot reload preserve/no-op/change OK")
    finally:
        window._ui_timer.stop()
        window._reload_timer.stop()
        window._confirm_page_discards = lambda: True
        window.close()
        app.processEvents()


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="scope_leave_guard_"))
    shutil.copytree(ROOT / "config", tmp / "config")
    app = QApplication([])
    try:
        print("wheel guard")
        test_wheel_guard(app)
        print("page save/revert")
        store = test_pages(app, tmp)
        print("records manual")
        test_records_manual(app, store, tmp)
        print("hot reload")
        test_hot_reload(app, store, tmp)
        print("navigation guard")
        test_navigation(app, store, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("smoke_leave_guard OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

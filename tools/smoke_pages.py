"""四页面无头冒烟：临时配置副本里构造页面、读写、刷新，不碰真实 config/。"""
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

from PySide6.QtWidgets import QApplication, QMessageBox


def _silent_box(*args, **kwargs):
    print("MSGBOX:", args[1] if len(args) > 1 else "", "|",
          args[2] if len(args) > 2 else "")
    return QMessageBox.Ok


QMessageBox.critical = staticmethod(_silent_box)
QMessageBox.information = staticmethod(_silent_box)
QMessageBox.warning = staticmethod(_silent_box)
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)

from scope.config import ConfigStore
from app.pages.diagnostics import DiagnosticsPage
from app.pages.logs import LogsPage
from app.pages.records import RecordsPage
from app.pages.settings import SettingsPage
from app.pages.station import StationPage
from app.services.events import EventBus
from app.services.records import RecordStore, export_clip


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="scope_pages_"))
    shutil.copytree(ROOT / "config", tmp / "config")
    os.chdir(tmp)
    app = QApplication([])
    store = ConfigStore(tmp / "config")
    events = EventBus(tmp / "logs")
    records = RecordStore(tmp / "data" / "records")

    station_page = StationPage(store, records, events,
                               app_cfg_getter=lambda: store.load_app())
    print("station page")
    assert station_page.list.count() >= 1, "工位列表为空"
    station_page.list.setCurrentRow(0)
    app.processEvents()
    station = station_page._collect()
    assert station is not None
    station_page.ed_name.setText(station.name + " · 冒烟")
    assert station_page._save(apply=False), "工位保存失败"
    assert "冒烟" in (store.load_station(station.id).name or "")
    clone = store.duplicate_station(station.id, "ST99", "冒烟副本")
    assert clone is not None
    station_page.refresh_stations("ST99")
    assert station_page._collect().id == "ST99"
    assert store.delete_station("ST99")
    station_page.refresh_stations(station.id)

    record = records.append({
        "station_id": station.id, "station_name": station.name,
        "recipe_id": "RP01", "recipe_name": "冒烟配方",
        "recipe_version": "1.0", "recipe_revision": 1,
        "calibration_id": "CL01", "source": str(ROOT / "参考视频.mp4"),
        "source_time_start": 20.0, "source_time_end": 21.0,
        "result": "ok", "required_done": 1, "required_total": 1,
        "steps_done": 1, "steps_total": 1, "cycle_time_s": 4.0,
        "operator": "tester", "operator_id": "E001",
        "shift": "白班", "shift_id": "day", "detail": "smoke",
        "manual_count": 1, "manual_by": ["张三"], "manual_by_ids": ["E002"],
        "manual_shifts": ["白班"], "manual_reasons": ["人工复核已确认"],
        "manual_reason_codes": ["recheck"],
        "manual_steps": [{
            "id": "s1", "name": "步骤1", "by": "张三", "by_id": "E002",
            "shift": "白班", "shift_id": "day",
            "reason": "人工复核已确认", "reason_code": "recheck",
            "at_s": 4.0}],
        "steps": [{"id": "s1", "name": "步骤1", "status": "ok",
                   "started_at_s": 0.0, "done_at_s": 4.0, "elapsed": 4.0,
                   "progress": 1.0, "detail": "人工确认完成",
                   "manual": True, "manual_by": "张三",
                   "manual_by_id": "E002", "manual_shift": "白班",
                   "manual_shift_id": "day",
                   "manual_reason": "人工复核已确认",
                   "manual_reason_code": "recheck", "manual_at_s": 4.0}],
        "alarms": [],
    }, [{"t": 1.0, "cycle_t": 0.0, "marked": 1, "rings": 2,
         "vacuum_cov": 0.0, "fg_ratio": 0.0, "inliers": 20,
         "track_ok": 1, "step:s1:progress": 0.0, "step:s1:status": "ing"},
        {"t": 5.0, "cycle_t": 4.0, "marked": 2, "rings": 2,
         "vacuum_cov": 0.5, "fg_ratio": 0.1, "inliers": 25,
         "track_ok": 1, "step:s1:progress": 1.0, "step:s1:status": "ok"}])
    assert record.get("id")
    assert len(records.list_records()) == 1
    data = records.get(record["id"])
    assert data and data.get("steps")
    assert len(records.signals(record["id"])) == 2
    csv_path = tmp / "out.csv"
    records.export_csv(records.list_records(), csv_path)
    assert csv_path.exists() and csv_path.stat().st_size > 100
    csv_text = csv_path.read_text(encoding="utf-8-sig")
    assert "step1_manual_by" in csv_text and "张三" in csv_text
    assert "manual_reason_codes" in csv_text and "recheck" in csv_text

    records_page = RecordsPage(store, records)
    records_page.on_show()
    app.processEvents()
    assert records_page.table.rowCount() == 1

    class _Ctx:
        def cancelled(self):
            return False

    xlsx_path = tmp / "out.xlsx"
    result = records_page._job_export_excel(_Ctx(), {}, str(xlsx_path))
    assert result.get("ok"), result
    try:
        from openpyxl import load_workbook
        wb = load_workbook(xlsx_path)
        assert "人工确认明细" in wb.sheetnames
        manual_ws = wb["人工确认明细"]
        assert manual_ws.max_row == 2, manual_ws.max_row
        assert manual_ws.cell(2, 6).value == "张三"
        assert manual_ws.cell(2, 11).value == "recheck"
    except ImportError:
        print("  openpyxl 未安装，跳过 Excel 明细断言")
    records_page.table.selectRow(0)
    app.processEvents()
    assert records_page.gantt._steps
    for i in range(records_page.cb_stats.count()):
        records_page.cb_stats.setCurrentIndex(i)
        app.processEvents()
    clip = tmp / "clip.mp4"
    clip_result = export_clip(None, ROOT / "参考视频.mp4", 20.0, 21.0, clip)
    assert clip_result.get("ok"), clip_result
    assert clip.exists() and clip.stat().st_size > 1000

    settings_page = SettingsPage(store, records, events, stop_engine=lambda: None)
    settings_page.ed_operator.setText("tester")
    from scope.config.roster import roster_from_dict
    settings_page._roster = roster_from_dict({
        "operators": ["张三", "李四"],
        "shifts": ["白班", "夜班", "中班"],
        "manual_reasons": ["原因A", "原因B"],
    })
    settings_page._fill_identity_choices()
    assert [settings_page.ed_operator.itemText(i) for i in
            range(settings_page.ed_operator.count())] == ["张三", "李四"]
    assert [settings_page.ed_shift.itemText(i) for i in
            range(settings_page.ed_shift.count())] == ["白班", "夜班", "中班"]
    settings_page.ed_operator.setText("tester")
    settings_page.sp_toast.setValue(3)
    settings_page.ck_sound.setChecked(True)
    settings_page.ck_record.setChecked(True)
    settings_page.ed_out_dir.setText("temp_out")
    settings_page.sp_out_scale.setValue(0.5)
    assert settings_page.save(), "设置保存失败"
    rec_cfg = store.load_app()["records"]
    assert rec_cfg["operator"] == "tester"
    saved_roster = store.load_roster()
    assert [(e.id, e.name) for e in saved_roster.operators] == [
        ("张三", "张三"), ("李四", "李四")]
    assert [e.name for e in saved_roster.shifts] == ["白班", "夜班", "中班"]
    assert [e.label for e in saved_roster.manual_reasons] == ["原因A", "原因B"]
    assert store.load_app()["output"]["record"] is True
    assert store.load_app()["alarm"]["sound"] is True
    settings_page._backup_config()
    backups = list((tmp / "backups").glob("config_*.zip"))
    assert backups, "配置备份未生成"
    settings_page.ed_operator.setText("changed")
    assert settings_page.save()
    assert settings_page.restore_from_zip(backups[0]), "配置恢复失败"
    assert store.load_app()["records"]["operator"] == "tester"

    logs_page = LogsPage(events)
    events.warn("冒烟告警", source="APP", kind="smoke")
    app.processEvents()
    logs_page.refresh()
    assert logs_page.table.rowCount() >= 1
    events.close()
    events2 = EventBus(tmp / "logs")
    assert events2.recent(limit=10), "重启后没有回读历史事件"
    assert events2.reload_history(7) >= 1
    events = events2

    diag = DiagnosticsPage(store, records, events,
                           current_getter=lambda: (
                               store.load_station(station.id),
                               store.load_recipe("RP01"),
                               store.load_calibration("CL01")),
                           engine_running_getter=lambda: False)
    diag.on_show()
    diag.ed_probe_path.setText(str(ROOT / "参考视频.mp4"))
    diag._run_probe()
    _wait_job(diag, app)
    assert "1920" in diag.probe_info.text(), diag.probe_info.text()

    diag.ed_sig_path.setText(str(records.root / record["signals_file"]))
    diag._load_signal_csv()
    assert diag.sig_channels.count() > 0
    assert diag.sig_chart._series, "信号图没有序列"

    diag.ed_color_path.setText(str(ROOT / "参考视频.mp4"))
    diag.sp_color_time.setValue(26.4)
    diag._run_color_frame()
    _wait_job(diag, app)
    assert not diag._image.isNull()
    diag._on_pick(100, 100)
    assert "BGR" in diag.lb_bgr.text()

    diag.ed_perf_video.setText(str(ROOT / "参考视频.mp4"))
    diag.sp_perf_start.setValue(20.0)
    diag.sp_perf_duration.setValue(1.0)
    diag._run_perf()
    _wait_job(diag, app, timeout=40.0)
    assert "FPS" in diag.perf_info.text(), diag.perf_info.text()

    diag.ed_track_path.setText(str(ROOT / "参考视频.mp4"))
    diag.sp_track_start.setValue(20.0)
    diag.sp_track_duration.setValue(1.0)
    diag._run_tracking()
    _wait_job(diag, app, timeout=40.0)
    assert "帧" in diag.track_info.text(), diag.track_info.text()

    diag.ed_sweep_path.setText(str(ROOT / "参考视频.mp4"))
    diag._refresh_sweep_steps()
    idx = diag.cb_sweep_step.findData("s4")
    assert idx >= 0
    diag.cb_sweep_step.setCurrentIndex(idx)
    idx = diag.cb_sweep_param.findData("abs_min")
    assert idx >= 0
    diag.cb_sweep_param.setCurrentIndex(idx)
    diag.sp_sweep_min.setValue(0.020)
    diag.sp_sweep_max.setValue(0.030)
    diag.sp_sweep_steps.setValue(2)
    diag.sp_sweep_start.setValue(30.0)
    diag.sp_sweep_duration.setValue(1.0)
    diag._run_sweep()
    _wait_job(diag, app, timeout=80.0)
    assert "最佳" in diag.sweep_info.text(), diag.sweep_info.text()

    diag.ed_weld_path.setText(str(ROOT / "参考视频.mp4"))
    diag.sp_weld_start.setValue(0.0)
    diag.sp_weld_end.setValue(25.0)
    diag._run_weld()
    _wait_job(diag, app, timeout=80.0)
    assert diag.weld_table.rowCount() == 52, diag.weld_info.text()
    assert "已标记" in diag.weld_info.text()

    for page in (station_page, records_page, settings_page, logs_page, diag):
        page.shutdown()
    events.close()
    shutil.rmtree(tmp, ignore_errors=True)
    print("smoke_pages OK")
    return 0


def _wait_job(page, app, timeout: float = 20.0) -> None:
    import time
    end = time.time() + timeout
    while page.jobs.busy and time.time() < end:
        app.processEvents()
        time.sleep(0.03)
    app.processEvents()
    assert not page.jobs.busy, "后台任务超时"


if __name__ == "__main__":
    raise SystemExit(main())

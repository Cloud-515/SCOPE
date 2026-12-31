"""主窗口：顶栏（工位/配方/运行控制）+ 左侧导航 + 页面栈 + 状态条。

界面只负责显示与配置，检测在 ``DetectEngine`` 线程里跑；两者之间用
容量为 1 的结果槽传递“最新一帧”，因此界面卡顿或开弹窗都不会拖慢检测。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import QCoreApplication, Qt, QTimer
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFrame,
                               QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QSizePolicy, QStackedWidget,
                               QVBoxLayout, QWidget)

from scope.config import ConfigStore
from scope.recording import ClipConfig, self_check
from scope.runtime import redact_url

from . import theme
from .dialogs.alarm_center import AlarmCenterDialog
from .dialogs.log_popup import LogPopupDialog
from .dialogs.manual_confirm import ManualConfirmDialog
from .dialogs.source_dialog import SourceDialog
from .pages.base import PageBase
from .pages.diagnostics import DiagnosticsPage
from .pages.live import LivePage
from .pages.logs import LogsPage
from .pages.recipe import RecipePage
from .pages.records import RecordsPage
from .pages.settings import SettingsPage
from .pages.station import StationPage
from .pages.studio import StudioPage
from .services.engine import DetectEngine
from .services.events import EventBus
from .services.alarms import (AlarmThrottle, alarm_key, is_alarm, load_acked,
                              save_acked)
from .services.records import CycleRecorder, RecordStore, result_label
from .services.trigger import TriggerServer
from .simplified import SimplifiedView
from .widgets.common import ElidedLabel
from .widgets.nav_button import NavButton
from .widgets.wheel_guard import install_wheel_guard

NAV_ITEMS = [
    ("live", "监控"),
    ("recipe", "配方"),
    ("calib", "配置台"),
    ("station", "工位"),
    ("records", "追溯"),
    ("diag", "诊断"),
    ("settings", "设置"),
    ("logs", "日志"),
]


class MainWindow(QMainWindow):
    """应用主窗口。"""

    def __init__(self, store: ConfigStore, app_cfg: dict | None = None,
                 autostart: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.store = store
        self.app_cfg = app_cfg or self.store.load_app()
        self.roster = self.store.load_roster()
        self._identity_operator = ""
        self._identity_shift = ""
        self._identity_operator_id = ""
        self._identity_shift_id = ""
        self.engine: DetectEngine | None = None
        self._sync_records_identity()
        self.autostart = autostart
        self.station = None
        self.recipe = None
        self.calib = None
        self.source_override: dict | None = None   # 本次运行临时选的视频源
        self._last_snap = None
        self._last_snap_ts = 0.0
        self._engine_started_ts = 0.0
        self._ui_diag_enabled = bool(
            ((self.app_cfg.get("output") or {}).get("diag") or {})
            .get("enabled", False))
        self._ui_diag_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._ui_diag_fh = None
        self._ui_diag_path: Path | None = None
        self._ui_last_tick0: float | None = None
        self._ui_diag_snap_ms = 0.0
        self._ui_diag_has_snap = False
        self._stream_state = ""
        self._stale_alert_ts = 0.0
        self._compact_topbar = False
        self._studio_mode = False
        self._subpage_mode = False
        self._ultra_compact = False
        self._lamp_labels = True
        self._source_desc = ""
        self._clock_over: bool | None = None
        self._started_at = 0.0
        self.events = EventBus()
        self._alarm_acked = load_acked(self.events.root)
        # 精简值守/报警横幅只显示本次运行产生的报警；历史 WARN 仍在报警中心可查
        self._alarm_window_start = datetime.now().astimezone().isoformat(
            timespec="seconds")
        self.events.added.connect(self._on_event_added)
        self.record_store = RecordStore()
        try:
            self.record_store.cleanup_stale_parts()
            self.record_store.ensure_index()
        except Exception:
            pass
        self.cycle_recorder = CycleRecorder(self.record_store, self.app_cfg,
                                            self.events)
        self.trigger_server: TriggerServer | None = None
        self._pending_clip_fields: dict[str, dict] = {}
        self.simplified_view: SimplifiedView | None = None
        self._normal_title = ""
        self._toast_timer = None
        self._initial_page_done = False
        rec_cfg = self.app_cfg.get("records") or {}
        legacy_days = int(rec_cfg.get("retention_days", 0) or 0)
        ok_days = int(rec_cfg.get("retention_ok_days", legacy_days) or 0)
        ng_days = int(rec_cfg.get("retention_ng_days", legacy_days) or 0)
        max_total = float(rec_cfg.get("max_total_gb", 0.0) or 0.0)
        try:
            if ok_days > 0 or ng_days > 0 or max_total > 0:
                self.record_store.cleanup_policy(ok_days, ng_days, max_total)
            self.record_store.cleanup_orphans()
            if ok_days > 0 or ng_days > 0:
                self.events.cleanup(max(ok_days, ng_days, 1))
        except Exception:
            pass

        self.setWindowTitle("SCOPE · 工位规范工序动作识别")
        try:
            from PySide6.QtGui import QIcon
            from .icon import icon_path
            _icon = icon_path()
            if _icon:
                self.setWindowIcon(QIcon(_icon))
        except Exception:
            pass
        win = (self.app_cfg.get("window") or {})
        self.resize(int(win.get("width", 1600)), int(win.get("height", 950)))
        self.setMinimumSize(1024, 680)
        if win.get("maximized"):
            self.showMaximized()

        self._normal_shell = QWidget()
        root = QVBoxLayout(self._normal_shell)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_topbar())

        body = QWidget()
        h = QHBoxLayout(body)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        h.addWidget(self._build_nav())
        self.pages = QStackedWidget()
        h.addWidget(self.pages, 1)
        root.addWidget(body, 1)
        self._root_stack = QStackedWidget()
        self._root_stack.addWidget(self._normal_shell)
        self.setCentralWidget(self._root_stack)
        self._build_toast()
        self._build_statusbar()
        self._build_pages()
        self._bind_shortcuts()

        self._ui_timer = QTimer(self)
        # Windows 默认计时器粒度 15.6ms：33ms 粗计时器会被抬到 ~47ms（21Hz），
        # 界面永远追不上 30fps 相机（实测 30% 快照积压）。PreciseTimer 才能稳定 25ms。
        self._ui_timer.setTimerType(Qt.PreciseTimer)
        self._ui_timer.timeout.connect(self._tick)
        self._ui_timer.start(25)                     # 40Hz 取最新快照（引擎 30~34fps）
        self._reload_timer = QTimer(self)
        self._reload_timer.timeout.connect(self._check_hot_reload)
        self._reload_timer.start(2000)

        self._run_startup_selfcheck()
        self._ack_transient_stale(self._alarm_window_start)
        self._refresh_alarm_bell()
        install_wheel_guard(QApplication.instance())
        self.load_configs(start=autostart)
        self._log(f"配置目录：{self.store.root.resolve()}",
                  source="CONFIG", kind="workspace")
        cal = self.calib
        if cal is not None and not any(
                g.rois for v in cal.views for g in v.groups):
            self._log(
                f"标定 {cal.id} 里没有任何检测区域，检测无法运行；"
                f"当前配置目录 {self.store.root.resolve()}。"
                "请确认启动工作区（SCOPE_HOME）或先完成标定。",
                level="WARN", source="CONFIG", kind="empty_calib")

    def _run_startup_selfcheck(self) -> None:
        try:
            clip = ClipConfig.from_dict(
                (self.app_cfg.get("output") or {}).get("clip") or {})
            if not clip.enabled:
                self._log("逐件录像未启用，跳过录像自检",
                          source="RECORD", kind="selfcheck")
                return
            result = self_check(clip, self.record_store.root)
            if result.get("errors"):
                text = "录像自检异常：" + "；".join(result["errors"])
                self._log(text, level="WARN", source="RECORD", kind="selfcheck")
                self._on_alarm("warning", text, "clip_failed")
            else:
                self._log(f"录像自检通过：{result.get('chosen')} · "
                          f"剩余 {result.get('free_gb', 0):.1f} GB",
                          source="RECORD", kind="selfcheck")
        except Exception as exc:
            self._log(f"录像自检失败：{exc}", level="WARN",
                      source="RECORD", kind="selfcheck")

    # ================================================================ 顶栏
    def _build_topbar(self) -> QWidget:
        self._topbar = QFrame()
        self._topbar.setObjectName("TopBar")
        outer = QVBoxLayout(self._topbar)
        outer.setContentsMargins(12, 4, 12, 4)
        outer.setSpacing(2)
        self._tb_row1 = QHBoxLayout()
        self._tb_row1.setSpacing(8)
        self._tb_row2 = QHBoxLayout()
        self._tb_row2.setSpacing(8)
        outer.addLayout(self._tb_row1)
        outer.addLayout(self._tb_row2)

        self._tb_logo = QLabel("SCOPE")
        self._tb_logo.setObjectName("LogoAccent")
        self.title_label = QLabel("工位规范工序动作识别")

        self.cb_station = QComboBox()
        self.cb_station.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_station.setMinimumContentsLength(8)
        self.cb_station.currentIndexChanged.connect(self._on_station_changed)
        self.cb_recipe = QComboBox()
        self.cb_recipe.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_recipe.setMinimumContentsLength(12)
        self.cb_recipe.setToolTip(
            "生产配方：切换后按该配方运行；草稿/归档需先在配方页设为「生效」")
        self.cb_recipe.currentIndexChanged.connect(self._on_recipe_changed)
        self.lbl_station_title = QLabel("工位")
        self.lbl_recipe_title = QLabel("生产配方")

        self.btn_source = QPushButton("视频源：未选择")
        self.btn_source.setProperty("role", "tool")
        self.btn_source.clicked.connect(lambda: self.choose_source())

        self.lamp_cam = self._lamp("相机")
        self.lamp_track = self._lamp("跟踪")
        self.btn_alarm = QPushButton("🔔")
        self.btn_alarm.setProperty("role", "tool")
        self.btn_alarm.setProperty("alarm", False)
        self.btn_alarm.setToolTip("报警中心")
        self.btn_alarm.clicked.connect(self.open_alarm_center)
        self.lbl_alarm_badge = QLabel("", self.btn_alarm)
        self.lbl_alarm_badge.setAlignment(Qt.AlignCenter)
        self.lbl_alarm_badge.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.lbl_alarm_badge.setFixedSize(16, 16)
        self.lbl_alarm_badge.hide()

        self.clock = QLabel("00:00.0")
        self.clock.setObjectName("Clock")
        self.lbl_studio_prod = QLabel("生产检测：未运行")
        self.lbl_studio_prod.setProperty("role", "dim")
        self.lbl_studio_prod.setStyleSheet(f"color:{theme.DIM};")
        self.btn_studio_stop_prod = QPushButton("停止生产")
        self.btn_studio_stop_prod.setProperty("role", "danger")
        self.btn_studio_stop_prod.setToolTip("停止正在运行的生产检测，再编辑标定框")
        self.btn_studio_stop_prod.clicked.connect(self.stop_engine)
        self.btn_studio_stop_prod.hide()
        self.btn_run = QPushButton("开始检测")
        self.btn_run.setProperty("role", "run")
        self.btn_run.clicked.connect(self.start_engine)
        self.btn_pause = QPushButton("暂停")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_engine)
        self.btn_validate = QPushButton("检查")
        self.btn_validate.setProperty("role", "tool")
        self.btn_validate.setToolTip("运行前检查（F1）")
        self.btn_validate.clicked.connect(self.run_preflight)

        self._layout_topbar(False)
        self._topbar.setFixedHeight(50)
        self._set_topbar_sizes(False)
        return self._topbar

    def _layout_topbar(self, compact: bool) -> None:
        """宽屏一行；窄屏两行，工位/配方占满第一行，避免名字被截断。"""
        for row in (self._tb_row1, self._tb_row2):
            while row.count():
                item = row.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setParent(self._topbar)
        r1, r2 = self._tb_row1, self._tb_row2
        if self._studio_mode:
            # 配置台模式：只保留工位/配方与生产状态，运行控制交给页内“试跑”
            r1.addWidget(self._tb_logo)
            r1.addSpacing(6)
            r1.addWidget(self.cb_station, 0)
            r1.addWidget(self.cb_recipe, 1)
            r1.addWidget(self.btn_alarm)
            r1.addStretch(1)
            r1.addWidget(self.lbl_studio_prod)
            r1.addWidget(self.btn_studio_stop_prod)
            r1.addSpacing(8)
            r1.addWidget(self.clock)
            return
        if self._subpage_mode:
            # 非监控页：只保留工位/生产配方与时钟，顶栏收成单行
            r1.addWidget(self._tb_logo)
            r1.addSpacing(6)
            r1.addWidget(self.cb_station, 0)
            r1.addWidget(self.cb_recipe, 1)
            r1.addWidget(self.btn_alarm)
            r1.addStretch(1)
            r1.addWidget(self.clock)
            return
        if compact:
            r1.addWidget(self._tb_logo)
            r1.addSpacing(6)
            r1.addWidget(self.cb_station, 0)
            r1.addWidget(self.cb_recipe, 1)
            r1.addWidget(self.btn_alarm)
            r2.addWidget(self.btn_source)
            r2.addWidget(self.lamp_cam)
            r2.addWidget(self.lamp_track)
            r2.addStretch(1)
            r2.addWidget(self.clock)
            r2.addSpacing(4)
            for btn in (self.btn_run, self.btn_pause, self.btn_stop):
                r2.addWidget(btn)
            r2.addWidget(self.btn_validate)
        else:
            r1.addWidget(self._tb_logo)
            r1.addWidget(self.title_label)
            r1.addSpacing(8)
            r1.addWidget(self.lbl_station_title)
            r1.addWidget(self.cb_station)
            r1.addSpacing(4)
            r1.addWidget(self.lbl_recipe_title)
            r1.addWidget(self.cb_recipe)
            r1.addSpacing(8)
            r1.addWidget(self.btn_source)
            r1.addSpacing(6)
            r1.addWidget(self.lamp_cam)
            r1.addWidget(self.lamp_track)
            r1.addWidget(self.btn_alarm)
            r1.addStretch(1)
            r1.addWidget(self.clock)
            r1.addSpacing(6)
            for btn in (self.btn_run, self.btn_pause, self.btn_stop):
                r1.addWidget(btn)
            r1.addWidget(self.btn_validate)

    def _lamp(self, text: str) -> QLabel:
        label = QLabel(f"● {text}")
        label.setProperty("fullText", text)
        label.setProperty("lampColor", theme.IDLE)
        label.setToolTip(text)
        label.setProperty("role", "caption")
        label.setStyleSheet(f"color:{theme.IDLE};")
        return label

    def _set_lamp(self, label: QLabel, text: str, color: str) -> None:
        label.setProperty("fullText", text)
        label.setToolTip(text)
        display = f"● {text}" if self._lamp_labels else "●"
        label.setText(display)
        if label.property("lampColor") != color:
            label.setProperty("lampColor", color)
            label.setStyleSheet(f"color:{color};")

    # ================================================================ 导航
    def _build_nav(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("NavBar")
        bar.setFixedWidth(64)
        v = QVBoxLayout(bar)
        v.setContentsMargins(2, 8, 2, 8)
        v.setSpacing(2)
        self._nav_buttons = []
        for index, (key, label) in enumerate(NAV_ITEMS):
            btn = NavButton(key, label)
            btn.setChecked(index == 0)
            btn.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            btn.setMinimumHeight(52)
            btn.clicked.connect(lambda _=False, i=index: self._goto_page(i))
            v.addWidget(btn)
            self._nav_buttons.append(btn)
        v.addStretch(1)
        return bar

    def _goto_page(self, index: int) -> None:
        if index < 0 or index >= self.pages.count():
            return
        current = self.pages.currentIndex()
        if index != current:
            # NavButton 在 clicked 前已自行勾选；先恢复当前页，取消时界面才不错位
            for i, btn in enumerate(self._nav_buttons):
                btn.setChecked(i == current)
            if not self._confirm_leave_page(self.pages.currentWidget(), current):
                return
        self.pages.setCurrentIndex(index)
        for i, btn in enumerate(self._nav_buttons):
            btn.setChecked(i == index)
        self._set_page_mode(NAV_ITEMS[index][0])
        page = self.pages.currentWidget()
        callback = getattr(page, "on_show", None)
        if callable(callback):
            try:
                callback()
            except Exception as exc:
                self._log(f"页面刷新失败：{exc}", level="ERROR")

    def _ask_leave_choice(self, label: str) -> str:
        """离开有未保存修改的配置页：返回 save / discard / cancel。"""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("未保存修改")
        box.setText(f"「{label}」有未保存修改，离开前先保存吗？")
        box.setInformativeText("选择「不保存」会还原为上次保存的版本。")
        btn_save = box.addButton("保存", QMessageBox.AcceptRole)
        box.addButton("不保存（还原）", QMessageBox.DestructiveRole)
        box.addButton("取消", QMessageBox.RejectRole)
        box.setDefaultButton(btn_save)
        box.exec()
        clicked = box.clickedButton()
        role = box.buttonRole(clicked) if clicked is not None else None
        if role == QMessageBox.AcceptRole:
            return "save"
        if role == QMessageBox.DestructiveRole:
            return "discard"
        return "cancel"

    def _confirm_leave_page(self, page, index: int) -> bool:
        """切页前处理当前页的未保存修改；返回 False 表示留在本页。"""
        dirty = getattr(page, "has_unsaved", None)
        try:
            if not callable(dirty) or not dirty():
                return True
        except Exception as exc:
            self._log(f"检查未保存修改失败：{exc}", level="ERROR")
            return True
        label = NAV_ITEMS[index][1] if 0 <= index < len(NAV_ITEMS) else "当前页"
        save = getattr(page, "save_pending", None)
        revert = getattr(page, "revert_pending", None)
        if not callable(save) or not callable(revert):
            legacy = getattr(page, "confirm_discard", None)
            return bool(legacy()) if callable(legacy) else True
        choice = self._ask_leave_choice(label)
        if choice == "cancel":
            return False
        try:
            if choice == "save":
                ok = bool(save())
                if not ok or page.has_unsaved():
                    self._set_status_message(
                        f"「{label}」未保存成功，仍停留在本页", "WARN")
                    return False
                return True
            ok = bool(revert())
            if not ok:
                self._set_status_message(
                    f"「{label}」还原失败，仍停留在本页", "WARN")
                return False
            return True
        except Exception as exc:
            self._log(f"离开页面处理失败：{exc}", level="ERROR")
            return False

    # ================================================================ 页面
    def _build_pages(self) -> None:
        self.live_page = LivePage()
        self.live_page.viewChanged.connect(self._on_view_changed)
        self.live_page.overlayChanged.connect(self._on_overlay_changed)
        self.live_page.loopChanged.connect(self._on_loop_changed)
        self.live_page.nextCycleRequested.connect(self._on_next_cycle)
        self.live_page.manualConfirmRequested.connect(self._on_manual_confirm)
        self.live_page.pickFileRequested.connect(lambda: self.choose_source("file"))
        self.live_page.pickCameraRequested.connect(lambda: self.choose_source())
        self.live_page.useStationSourceRequested.connect(self.use_station_source)
        self.pages.addWidget(self.live_page)

        self.recipe_page = RecipePage(self.store, self)
        self.studio_page = StudioPage(self.store, self)
        self.station_page = StationPage(
            self.store, self.record_store, self.events,
            app_cfg_getter=lambda: self.app_cfg, parent=self)
        self.station_page.stationsChanged.connect(self._on_stations_changed)
        self.station_page.stationApplied.connect(self._on_station_applied)
        self.records_page = RecordsPage(
            self.store, self.record_store, self,
            engine_busy_getter=lambda: self.engine is not None)
        self.diagnostics_page = DiagnosticsPage(
            self.store, self.record_store, self.events,
            current_getter=lambda: (self.station, self.recipe, self.calib),
            engine_running_getter=lambda: self.engine is not None, parent=self)
        self.settings_page = SettingsPage(
            self.store, self.record_store, self.events,
            stop_engine=lambda: self.stop_engine(wait=True), parent=self)
        self.settings_page.settingsChanged.connect(self._apply_app_settings)
        self.settings_page.configRestored.connect(self._on_config_restored)
        self.settings_page.captureEmptyRequested.connect(self._capture_empty_ref)
        self.settings_page.captureFlowRequested.connect(self._capture_flow_ref)
        self.settings_page.simplifiedRequested.connect(self.enter_simplified)
        self.logs_page = LogsPage(self.events, self)

        for page in (self.recipe_page, self.studio_page, self.station_page,
                     self.records_page, self.diagnostics_page,
                     self.settings_page, self.logs_page):
            self.pages.addWidget(page)

    def _build_toast(self) -> None:
        self._toast = QLabel("", self)
        self._toast.setObjectName("Toast")
        self._toast.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._toast.setWordWrap(True)
        self._toast.setMaximumWidth(460)
        self._toast.hide()
        self._toast_items: list[tuple[str, str]] = []
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._hide_toast)

    def _show_toast(self, text: str, level: str = "warning") -> None:
        seconds = int((self.app_cfg.get("alarm") or {}).get("toast_seconds", 6) or 0)
        if seconds <= 0:
            return
        # 连续报警不互相覆盖：最多保留最近 3 条，同一位置堆叠显示
        self._toast_items.append((str(text), str(level)))
        self._toast_items = self._toast_items[-3:]
        severity = max(self._toast_items,
                       key=lambda item: {"critical": 3, "warning": 2}.get(
                           item[1], 1))[1]
        color = {"critical": theme.BLOCK, "warning": theme.WARN}.get(
            severity, theme.ACCENT)
        self._toast.setStyleSheet(
            f"background:{theme.PANEL2};border:1px solid {color};"
            f"border-left:4px solid {color};border-radius:6px;"
            f"color:{theme.TEXT};padding:9px 12px;font-size:{theme.TYPE['bodySm']}px;")
        self._toast.setText("\n".join(item[0] for item in self._toast_items))
        self._toast.adjustSize()
        self._toast.move(max(10, self.width() - self._toast.width() - 26), 62)
        self._toast.show()
        self._toast.raise_()
        self._toast_timer.start(seconds * 1000)

    def _hide_toast(self) -> None:
        self._toast.hide()
        self._toast_items.clear()

    # ================================================================ 报警中心
    def _alarm_entries(self, limit: int = 500) -> list[dict]:
        return [e for e in self.events.recent(limit=limit) if is_alarm(e)]

    def _on_event_added(self, entry: dict) -> None:
        if is_alarm(entry):
            self._refresh_alarm_bell()

    def _refresh_alarm_bell(self) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        entries = self._alarm_entries(5000)
        unread = sum(
            1 for entry in entries
            if str(entry.get("ts") or "").startswith(today)
            and alarm_key(entry) not in self._alarm_acked)
        self.btn_alarm.setText("🔔")
        self.btn_alarm.setToolTip(
            f"报警中心 · 今日未确认 {unread} 条" if unread else "报警中心")
        if unread:
            self.lbl_alarm_badge.setText("9+" if unread > 9 else str(unread))
            self.lbl_alarm_badge.setStyleSheet(
                f"background:{theme.WARN};color:#10151f;border-radius:8px;"
                f"font-size:{theme.TYPE['caption']}px;font-weight:600;")
            self.lbl_alarm_badge.show()
            self.lbl_alarm_badge.raise_()
            self._position_alarm_badge()
        else:
            self.lbl_alarm_badge.hide()
        if bool(self.btn_alarm.property("alarm")) != bool(unread):
            self.btn_alarm.setProperty("alarm", bool(unread))
            try:
                self.btn_alarm.style().unpolish(self.btn_alarm)
                self.btn_alarm.style().polish(self.btn_alarm)
            except Exception:
                pass

    def _position_alarm_badge(self) -> None:
        if not hasattr(self, "lbl_alarm_badge"):
            return
        x = max(0, self.btn_alarm.width() - self.lbl_alarm_badge.width() - 1)
        self.lbl_alarm_badge.move(x, 1)

    def _ack_alarms(self, keys: list[str]) -> None:
        self._alarm_acked.update(str(key) for key in keys if key)
        save_acked(self.events.root, self._alarm_acked)
        self._refresh_alarm_bell()

    def _ack_transient_stale(self, cutoff: str | None = None) -> None:
        """自动确认“视频断流”这类瞬时报警。

        断流恢复后报警已无意义；重启/重新开始检测时，上一次运行留下的断流
        报警也不该继续占据精简值守的红色横幅。
        """
        cutoff = str(cutoff or self._alarm_window_start)
        keys = [alarm_key(e) for e in self._alarm_entries(5000)
                if str(e.get("kind") or "") == "video_stale"
                and str(e.get("ts") or "") < cutoff
                and alarm_key(e) not in self._alarm_acked]
        if keys:
            self._ack_alarms(keys)

    def open_alarm_center(self) -> None:
        dialog = AlarmCenterDialog(
            self._alarm_entries(1000), self._alarm_acked,
            on_ack=self._ack_alarms, parent=self)
        dialog.exec()
        if dialog.open_logs:
            self.open_logs_page()
        self._refresh_alarm_bell()

    def open_logs_page(self) -> None:
        # 精简值守下“看日志”应该留在当前画面弹窗，不能悄悄退出精简切页
        if (self.simplified_view is not None
                and self._root_stack.currentWidget() is self.simplified_view):
            LogPopupDialog(self.events, self).exec()
            return
        for index, (key, _label) in enumerate(NAV_ITEMS):
            if key == "logs":
                self._goto_page(index)
                return

    # ================================================================ 精简值守
    def enter_simplified(self) -> None:
        if self.simplified_view is None:
            self.simplified_view = SimplifiedView(self, self._root_stack)
            self.simplified_view.exitRequested.connect(self.exit_simplified)
            self._root_stack.addWidget(self.simplified_view)
        if self._root_stack.currentWidget() is self.simplified_view:
            return
        self._normal_title = self.windowTitle()
        self._root_stack.setCurrentWidget(self.simplified_view)
        self.statusBar().setVisible(False)
        self._toast.hide()
        self.setWindowTitle("SCOPE · 精简值守")
        self.simplified_view.activate()
        if self._last_snap is not None:
            self.simplified_view.update_snapshot(self._last_snap)

    def exit_simplified(self) -> None:
        if self.simplified_view is None:
            return
        self.simplified_view.deactivate()
        self._root_stack.setCurrentWidget(self._normal_shell)
        self.statusBar().setVisible(True)
        if self.station is not None and self.recipe is not None:
            self.setWindowTitle(
                f"SCOPE · {self.station.name} · {self.recipe.name} "
                f"v{self.recipe.version}")
        else:
            self.setWindowTitle(self._normal_title or "SCOPE")

    def resizeEvent(self, event) -> None:                     # noqa: N802
        super().resizeEvent(event)
        # 构造期 showMaximized()/布局激活也会触发 resize；此时顶栏和 Toast
        # 还没建出来，直接跳过，等 UI 建完后的 resize 再排版。
        if not hasattr(self, "_toast"):
            return
        self._apply_topbar_compact()
        if self._toast.isVisible():
            self._toast.move(max(10, self.width() - self._toast.width() - 26), 62)

    def _apply_topbar_compact(self) -> None:
        """窄屏切两行顶栏：工位/配方占满第一行，名字不再被截断。"""
        compact = self.width() < 1650
        if compact == self._compact_topbar:
            return
        self._compact_topbar = compact
        self._layout_topbar(compact)
        self._topbar.setFixedHeight(
            50 if (self._studio_mode or self._subpage_mode or not compact) else 84)
        self._set_topbar_sizes(compact)
        if compact:
            self._lamp_labels = True
            for lamp in (self.lamp_cam, self.lamp_track):
                full = str(lamp.property("fullText") or "")
                lamp.setText(f"● {full}")

    def _set_page_mode(self, page_key: str) -> None:
        """按当前页切换顶栏：配置台/非监控页收成单行，监控页保留运行控制。"""
        studio = page_key == "calib"
        subpage = page_key not in ("live", "calib")
        if studio == self._studio_mode and subpage == self._subpage_mode:
            return
        self._studio_mode = studio
        self._subpage_mode = subpage
        self._layout_topbar(self._compact_topbar)
        self._topbar.setFixedHeight(
            50 if (studio or subpage or not self._compact_topbar) else 84)
        self._set_topbar_sizes(self._compact_topbar)
        if studio:
            self._refresh_studio_prod()

    def _refresh_studio_prod(self) -> None:
        if self.engine is None:
            text, color = "生产检测：未运行", theme.DIM
        elif self.engine.is_paused():
            text, color = "生产检测：已暂停", theme.WARN
        else:
            text, color = "生产检测：运行中 · 改框前先停止", theme.WARN
        if text != self.lbl_studio_prod.text():
            self.lbl_studio_prod.setText(text)
            self.lbl_studio_prod.setStyleSheet(f"color:{color};")
        self.btn_studio_stop_prod.setVisible(
            self._studio_mode and self.engine is not None)

    def _set_topbar_sizes(self, compact: bool) -> None:
        studio = self._studio_mode
        subpage = self._subpage_mode
        show_title = not (compact or studio or subpage)
        self.title_label.setVisible(show_title)
        self.lbl_station_title.setVisible(show_title)
        self.lbl_recipe_title.setVisible(show_title)
        for widget in (self.btn_source, self.lamp_cam, self.lamp_track,
                       self.btn_run, self.btn_pause, self.btn_stop,
                       self.btn_validate):
            widget.setVisible(not (studio or subpage))
        self.lbl_studio_prod.setVisible(studio)
        self.btn_studio_stop_prod.setVisible(
            studio and self.engine is not None)
        if studio:
            self.cb_station.setMinimumWidth(260)
            self.cb_recipe.setMinimumWidth(380)
            self.btn_alarm.setFixedWidth(50)
            self._position_alarm_badge()
            return
        if subpage:
            self.cb_station.setMinimumWidth(300)
            self.cb_recipe.setMinimumWidth(420)
            self.btn_alarm.setFixedWidth(50)
            self._position_alarm_badge()
            return
        if compact:
            self.cb_station.setMinimumWidth(300)
            self.cb_recipe.setMinimumWidth(420)
            self.btn_source.setFixedWidth(100)
            self.btn_source.setText("视频源")
            self.btn_alarm.setFixedWidth(50)
            self.btn_run.setText("开始")
            for btn in (self.btn_run, self.btn_pause, self.btn_stop,
                        self.btn_validate):
                btn.setFixedWidth(64)
        else:
            self.cb_station.setMinimumWidth(190)
            self.cb_recipe.setMinimumWidth(360)
            self.btn_source.setMinimumWidth(140)
            self.btn_source.setMaximumWidth(220)
            self.btn_source.setText(f"视频源：{self._source_desc}")
            self.btn_alarm.setFixedWidth(40)
            self.btn_run.setText("开始检测")
            for btn in (self.btn_run, self.btn_pause, self.btn_stop,
                        self.btn_validate):
                btn.setMinimumWidth(0)
                btn.setMaximumWidth(16777215)
        self._position_alarm_badge()

    # ================================================================ 状态条
    def _build_statusbar(self) -> None:
        bar = QFrame()
        bar.setObjectName("StatusBar")
        bar.setFixedHeight(26)
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 0, 12, 0)
        h.setSpacing(16)
        self.sb_source = QLabel("未连接")
        self.sb_fps = QLabel("FPS —")
        self.sb_frames = QLabel("帧 —")
        self.sb_rec = QLabel("REC —")
        self.sb_msg = ElidedLabel("就绪")
        self.sb_clock = QLabel("")
        for widget in (self.sb_source, self.sb_fps, self.sb_frames, self.sb_rec):
            h.addWidget(widget)
        h.addWidget(self.sb_msg, 1)
        h.addWidget(self.sb_clock)
        self.setStatusBar(None)
        self.statusBar().addPermanentWidget(bar, 1)
        self.statusBar().setStyleSheet("QStatusBar{background:%s;border-top:1px solid %s;}"
                                      % (theme.PANEL2, theme.LINE))
        self.statusBar().setSizeGripEnabled(False)

    # ================================================================ 快捷键
    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("F5"), self, activated=self._f5)
        QShortcut(QKeySequence("F6"), self, activated=self._f6)
        QShortcut(QKeySequence("F7"), self, activated=self._f7)
        QShortcut(QKeySequence("Ctrl+Q"), self, activated=self.close)
        QShortcut(QKeySequence("F1"), self, activated=self.run_preflight)

    def _f5(self) -> None:
        """F5：配置台=试跑；其它页未开始则开始检测，已开始则暂停/继续。"""
        if self._studio_mode:
            self.studio_page.start_trial()
            return
        if self.engine is None:
            self.start_engine()
        else:
            self._toggle_pause()

    def _f6(self) -> None:
        if self._studio_mode:
            self.studio_page.stop_trial()
        else:
            self.stop_engine()

    def _f7(self) -> None:
        if self._studio_mode:
            self.studio_page.choose_video()
        else:
            self.choose_source()

    # ================================================================ 配置
    def load_configs(self, start: bool = False,
                     preserve_current: bool = False,
                     persist_binding: bool = True) -> bool:
        """加载工位/配方/标定并刷新下拉框（避免触发递归重载）。

        ``preserve_current=True`` 用于热重载/恢复：优先保持当前工位/配方，
        不再被 live.default_station/default_recipe 抢走。返回运行时配置是否变化。
        """
        self.cb_station.blockSignals(True)
        self.cb_recipe.blockSignals(True)
        stations = self.store.list_stations()
        self.cb_station.clear()
        for st in stations:
            self.cb_station.addItem(f"{st.id} {st.name}", st.id)
        recipes = self.store.list_recipes(include_archived=False)
        if not recipes:
            recipes = self.store.list_recipes(include_archived=True)
        self.cb_recipe.clear()
        for rp in recipes:
            self.cb_recipe.addItem(self._recipe_combo_text(rp), rp.id)
        self.cb_station.blockSignals(False)
        self.cb_recipe.blockSignals(False)
        changed = False
        if stations:
            live_cfg = self.app_cfg.get("live") or {}
            current_sid = str(getattr(self.station, "id", "") or "")
            current_rid = str(getattr(self.recipe, "id", "") or "")

            def _recipe_ok(rid: str) -> bool:
                if not rid:
                    return False
                try:
                    return self.store.load_recipe(rid) is not None
                except Exception:
                    return False

            if preserve_current and current_sid and any(
                    st.id == current_sid for st in stations):
                sid = current_sid
            else:
                default_sid = str(live_cfg.get("default_station") or "")
                sid = (default_sid if any(st.id == default_sid for st in stations)
                       else stations[0].id)
            if preserve_current and current_rid and _recipe_ok(current_rid):
                rid = current_rid
            else:
                default_rid = str(live_cfg.get("default_recipe") or "")
                rid = default_rid if _recipe_ok(default_rid) else None
            changed = self.apply_config(sid, rid, start=start,
                                        persist_binding=persist_binding)
        errors = list(getattr(self.store, "load_errors", []) or [])
        if getattr(self.store, "load_errors", None) is not None:
            self.store.load_errors.clear()
        for path, err in errors[:10]:
            self._log(f"配置读取失败，已跳过 {os.path.basename(path)}：{err}",
                      level="WARN", source="CONFIG")
        self.store.mark_clean()
        self._goto_initial_page()
        return changed

    def _goto_initial_page(self) -> None:
        if self._initial_page_done:
            return
        self._initial_page_done = True
        key = str((self.app_cfg.get("live") or {}).get("start_page", "live") or "live")
        for i, (name, _label) in enumerate(NAV_ITEMS):
            if name == key:
                self._goto_page(i)
                return
        self._goto_page(0)

    @staticmethod
    def _recipe_runtime_equal(a, b) -> bool:
        """比较两份配方是否会影响运行；revision/updated_at 不算。"""
        if a is None or b is None:
            return a is b
        da, db = asdict(a), asdict(b)
        for key in ("revision", "updated_at"):
            da.pop(key, None)
            db.pop(key, None)
        return da == db

    def _runtime_config_equal(self, station, recipe, calib) -> bool:
        return (self.station is not None and self.recipe is not None
                and self.calib is not None
                and self.station == station
                and self._recipe_runtime_equal(self.recipe, recipe)
                and self.calib == calib)

    def apply_config(self, station_id: str, recipe_id: str | None = None,
                     start: bool = False,
                     persist_binding: bool = True) -> bool:
        """切换工位/配方。**不会**自动开始检测——开始识别只由按钮决定。

        ``persist_binding=False`` 用于热重载/CLI 临时覆盖：不把当前配方
        写回工位配置。返回运行时配置是否真的变化。
        """
        station = self.store.load_station(station_id)
        if station is None:
            self._log(f"找不到工位配置 {station_id}", level="ERROR",
                      source="CONFIG", alarm=True)
            return False
        recipe = self.store.load_recipe(recipe_id or station.recipe_id)
        calib = self.store.load_calibration(station.calibration_id)
        if recipe is None:
            self._log(f"找不到配方 {station.recipe_id}", level="ERROR",
                      source="CONFIG", alarm=True)
            return False
        if calib is None:
            self._log(f"找不到标定 {station.calibration_id}", level="ERROR",
                      source="CONFIG", alarm=True)
            return False
        if self._runtime_config_equal(station, recipe, calib):
            # 热重载只有 app.json / 无内容保存时：不重置画面、不停引擎
            self._sync_combos(station, recipe)
            if start and self.engine is None:
                self.start_engine()
            return False
        was_running = self.engine is not None
        self.stop_engine(wait=True)                # 先停，避免边跑边换配置
        self.station, self.recipe, self.calib = station, recipe, calib
        bound = self._persist_recipe_binding() if persist_binding else False
        self._sync_combos(station, recipe)
        self.setWindowTitle(f"SCOPE · {station.name} · {recipe.name} v{recipe.version}")
        self.live_page.set_recipe(recipe)
        if self.recipe_page is not None:
            self.recipe_page.set_recipe(recipe)
            # set_recipe 在同一配方时会直接返回，这里补一次标记刷新（启动时尤其需要）
            self.recipe_page.refresh_binding_badge()
        if self.studio_page is not None:
            try:
                self.studio_page.refresh_production_badge()
                self.studio_page.refresh_calib_views()
            except Exception:                       # 配置台还没建好也不该拦住应用配置
                pass
        self.live_page.clear_alarms()
        self.live_page.reset_signals()
        self.live_page.set_view(str((self.app_cfg.get("live") or {}).get("view", "raw")))
        self.live_page.show_empty_state(self.source_description())
        self._update_source_label()
        for page in (self.station_page, self.records_page,
                     self.settings_page, self.diagnostics_page):
            callback = getattr(page, "on_config_changed", None)
            if callable(callback):
                try:
                    callback()
                except Exception as exc:
                    self._log(f"页面配置刷新失败：{exc}", level="ERROR")
        self._log(f"已载入 {station.id} / {recipe.id} / {calib.id}"
                  + ("；已绑定为该工位的生产配方" if bound else "")
                  + ("；检测已停止，确认视频源后点「开始检测」" if was_running else ""))
        if start:
            self.start_engine()
        return True

    def _persist_recipe_binding(self) -> bool:
        """把当前配方写回工位配置，让“生产配方”在重启后仍是同一份。

        顶栏和配方页下拉是同一个选择，绑定只存这一处；不写回的话重启会静默
        回到工位文件里的旧配方，删除旧配方时也会被“仍被工位使用”卡住。
        """
        station = self.station
        if station is None or self.recipe is None:
            return False
        if str(station.recipe_id) == str(self.recipe.id):
            return False
        station.recipe_id = str(self.recipe.id)
        try:
            self.store.save_station(station)
            # 自己刚写的文件不该被热重载当成外部改动，否则会再停一次检测
            self.store.mark_clean()
        except OSError as exc:
            self._log(f"保存工位配方绑定失败：{exc}")
            return False
        return True

    @staticmethod
    def _recipe_combo_text(recipe) -> str:
        """顶栏与配方页共用同一份文案；草稿/归档明确标出来，防止误当生产。"""
        text = f"{recipe.id}  {recipe.name}  v{recipe.version} · r{recipe.revision}"
        label = {"draft": "草稿", "archived": "归档"}.get(
            str(getattr(recipe, "status", "")), "")
        return f"{text} · {label}" if label else text

    def _fill_recipe_combo(self) -> None:
        """重新扫描 recipes/ 目录并填充顶栏下拉（新建/复制/另存为后调用）。"""
        recipes = self.store.list_recipes(include_archived=False)
        if not recipes:
            recipes = self.store.list_recipes(include_archived=True)
        self.cb_recipe.blockSignals(True)
        self.cb_recipe.clear()
        for rp in recipes:
            self.cb_recipe.addItem(self._recipe_combo_text(rp), rp.id)
        self.cb_recipe.blockSignals(False)

    def _sync_combos(self, station, recipe) -> None:
        self.cb_station.blockSignals(True)
        self.cb_recipe.blockSignals(True)
        i = self.cb_station.findData(station.id)
        if i >= 0:
            self.cb_station.setCurrentIndex(i)
        # 配方页新建/复制/另存为后，顶栏可能还没有这一项；先补列表再选中。
        if self.cb_recipe.findData(recipe.id) < 0:
            self.cb_recipe.blockSignals(False)
            self._fill_recipe_combo()
            self.cb_recipe.blockSignals(True)
        i = self.cb_recipe.findData(recipe.id)
        if i >= 0:
            # 改名/改版本保存并应用后，顶栏文案要跟着更新（不能只切选中项）
            self.cb_recipe.setItemText(i, self._recipe_combo_text(recipe))
            self.cb_recipe.setCurrentIndex(i)
        self.cb_station.setToolTip(self.cb_station.currentText())
        self.cb_recipe.setToolTip(self.cb_recipe.currentText())
        self.cb_station.blockSignals(False)
        self.cb_recipe.blockSignals(False)

    def _on_station_changed(self, _index: int) -> None:
        sid = self.cb_station.currentData()
        if sid and (self.station is None or sid != self.station.id):
            if not self._confirm_page_discards():
                self._sync_combos(self.station, self.recipe)
                return
            self.apply_config(sid)

    def _on_recipe_changed(self, _index: int) -> None:
        rid = self.cb_recipe.currentData()
        if rid and self.station and rid != self.recipe.id:
            target = self.store.load_recipe(str(rid))
            if target is not None and target.status != "active":
                label = {"draft": "草稿", "archived": "归档"}.get(
                    str(target.status), str(target.status))
                QMessageBox.warning(
                    self, "生产配方",
                    f"配方 {rid} 当前状态是「{label}」，不能作为生产配方。\n"
                    "请先在配方页把它改为「生效」并保存。")
                self._sync_combos(self.station, self.recipe)
                return
            if not self._confirm_page_discards():
                self._sync_combos(self.station, self.recipe)
                return
            self.apply_config(self.station.id, rid)

    def _confirm_page_discards(self) -> bool:
        """切换工位/配方前，依次询问所有有未保存修改的页面。"""
        for page in (getattr(self, "recipe_page", None),
                     getattr(self, "station_page", None),
                     getattr(self, "settings_page", None)):
            if page is None:
                continue
            try:
                if page.has_unsaved() and not page.confirm_discard():
                    return False
            except Exception:
                continue
        return True

    # ================================================================ 工位页联动
    def _refresh_station_combo(self, select_id: str = "") -> None:
        stations = self.store.list_stations()
        self.cb_station.blockSignals(True)
        self.cb_station.clear()
        for st in stations:
            self.cb_station.addItem(f"{st.id} {st.name}", st.id)
        target = select_id or (self.station.id if self.station else "")
        idx = self.cb_station.findData(target)
        if idx >= 0:
            self.cb_station.setCurrentIndex(idx)
        self.cb_station.blockSignals(False)

    def _on_stations_changed(self, sid: str) -> None:
        """工位页保存/删除后：当前工位重载，其他工位只刷新下拉。"""
        stations = self.store.list_stations()
        current_id = self.station.id if self.station else ""
        if not stations:
            self.stop_engine(wait=True)
            self.station = self.recipe = self.calib = None
            self._refresh_station_combo()
            self.live_page.show_empty_state("")
            self._log("没有可用工位配置", level="ERROR", source="CONFIG",
                      alarm=True)
            return
        if current_id and any(st.id == current_id for st in stations):
            self._refresh_station_combo(current_id)
            if sid == current_id:
                self.source_override = None
                self.apply_config(current_id)
            return
        # 当前工位被删除：切到第一个
        self._refresh_station_combo(stations[0].id)
        self.source_override = None
        self.apply_config(stations[0].id)
        self._log(f"当前工位已删除，已切换到 {stations[0].id}", source="CONFIG")

    def _on_station_applied(self, sid: str) -> None:
        self.source_override = None
        self.apply_config(sid)
        self._log(f"工位 {sid} 已应用；检测未自动开始", source="CONFIG")

    def _capture_empty_ref(self) -> None:
        if self.engine is None or self._last_snap is None:
            QMessageBox.information(
                self, "采集空场基准",
                "请先开始检测，等画面稳定且工位上没有工件后再采集。")
            return
        rect = getattr(self._last_snap, "rect", None)
        if rect is None or getattr(rect, "size", 0) == 0:
            QMessageBox.information(self, "采集空场基准", "当前没有可用的矫正视图。")
            return
        station_id = self.station.id if self.station else "ST"
        path = Path(self.store.root) / "empty_refs" / f"{station_id}.png"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", rect)
            if not ok:
                raise OSError("PNG 编码失败")
            buf.tofile(str(path))
        except Exception as exc:
            QMessageBox.critical(self, "采集空场基准", f"写入失败：{exc}")
            return
        stored = str(path)
        try:
            stored = str(path.relative_to(Path(self.store.root).parent))
        except ValueError:
            pass
        self.app_cfg.setdefault("cycle", {})["empty_ref"] = stored
        self.settings_page.set_empty_ref(stored)
        self._log(f"空场基准已采集：{stored}", source="CONFIG", kind="empty_ref")

    def _capture_flow_ref(self) -> None:
        """采集流向检测窗的空场基准（原始画面裁剪，不是渲染叠加图）。"""
        if self.engine is None or self._last_snap is None:
            QMessageBox.information(
                self, "采集流向空场基准",
                "请先开始检测，等画面稳定且检测窗内没有产品后再采集。")
            return
        snap = self._last_snap
        crop = getattr(snap, "gate_crop", None)
        if crop is None or getattr(crop, "size", 0) == 0:
            QMessageBox.information(
                self, "采集流向空场基准",
                "当前没有可用的流向检测窗；请先在设置里选择「流向分件」并开始检测。")
            return
        if bool(getattr(snap, "gate_present", False)):
            QMessageBox.warning(
                self, "采集流向空场基准",
                "检测窗内仍有产品/干扰，请先清空检测窗再采集。")
            return
        station_id = self.station.id if self.station else "ST"
        path = Path(self.store.root) / "empty_refs" / f"{station_id}_flow.png"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", crop)
            if not ok:
                raise OSError("PNG 编码失败")
            buf.tofile(str(path))
        except Exception as exc:
            QMessageBox.critical(self, "采集流向空场基准", f"写入失败：{exc}")
            return
        stored = str(path)
        try:
            stored = str(path.relative_to(Path(self.store.root).parent))
        except ValueError:
            pass
        flow = self.app_cfg.setdefault("cycle", {}).setdefault("flow", {})
        flow["ref"] = stored
        window = list(getattr(snap, "gate_window_norm", ()) or ())
        if len(window) == 4:
            flow["window"] = [round(float(v), 6) for v in window]
        self.settings_page.set_flow_ref(stored, window if len(window) == 4 else None)
        self._log(f"流向空场基准已采集：{stored}",
                  source="CONFIG", kind="flow_ref")

    def _apply_app_settings(self, cfg: dict) -> None:
        self.app_cfg = cfg or self.app_cfg
        self.cycle_recorder.set_app_cfg(self.app_cfg)
        self.roster = self.store.load_roster()
        self._sync_records_identity()
        live = self.app_cfg.get("live") or {}
        view = str(live.get("view", "raw"))
        overlay = live.get("overlay") or {}
        self.live_page.set_view(view)
        self.live_page.set_overlays(overlay)
        if self.engine is not None:
            self.engine.set_view(view)
            self.engine.set_display(**overlay)
        self._log("系统设置已应用", source="CONFIG", kind="app_applied")

    def _sync_records_identity(self) -> None:
        """把 app.json 默认身份解析成主数据里的显示名 + ID，交给引擎锁存。"""
        rec_cfg = self.app_cfg.get("records") or {}
        operator = str(rec_cfg.get("operator", "") or "").strip()
        shift = str(rec_cfg.get("shift", "") or "").strip()
        op = self.roster.operator(operator)
        sh = self.roster.shift(shift)
        self._identity_operator = op.name if op is not None else operator
        self._identity_shift = sh.name if sh is not None else shift
        self._identity_operator_id = op.id if op is not None else ""
        self._identity_shift_id = sh.id if sh is not None else ""
        if self.engine is not None:
            self.engine.set_records_identity(
                self._identity_operator, self._identity_shift,
                operator_id=self._identity_operator_id,
                shift_id=self._identity_shift_id)

    def _on_config_restored(self) -> None:
        self.stop_engine(wait=True)
        self.app_cfg = self.store.load_app()
        self.cycle_recorder.set_app_cfg(self.app_cfg)
        self.load_configs(start=False, preserve_current=True,
                          persist_binding=False)
        self._apply_app_settings(self.app_cfg)
        self._log("配置已从备份恢复并重新载入", source="CONFIG", kind="restore")

    # ================================================================ 视频源
    def source_description(self) -> str:
        """当前生效的视频源的可读描述。"""
        sel = self.source_override
        if sel is None:
            if self.station is None:
                return "未选择"
            cams = self.station.enabled_cameras()
            if len(cams) > 1:
                return (f"多相机 {len(cams)} 路：" +
                        " / ".join(f"{c.id} {c.name}" for c in cams))
            cam = self.station.camera
            src = cam.source
            device_index, rtsp = cam.device_index, cam.rtsp
            hik_serial = str(getattr(cam, "hik_serial", "") or "")
            path = cam.fallback_file
        else:
            src = sel.get("source", "file")
            device_index = sel.get("device_index", 0)
            rtsp = sel.get("rtsp", "")
            hik_serial = str(sel.get("hik_serial", "") or "")
            path = sel.get("fallback_file", "")
        if src == "device":
            return f"摄像头 #{device_index}"
        if src == "rtsp":
            return f"RTSP {redact_url(rtsp)[:36]}" if rtsp else "RTSP（未填地址）"
        if src == "hik":
            return f"海康相机 {hik_serial}" if hik_serial else "海康相机（未选序列号）"
        return os.path.basename(path) if path else "未选择视频文件"

    def _source_usable(self) -> bool:
        """文件源必须文件存在，否则视为还没选好源。"""
        sel = self.source_override
        cam = self.station.camera if self.station else None
        src = (sel or {}).get("source") or (cam.source if cam else "file")
        if src == "rtsp":
            return bool((sel or {}).get("rtsp") or (cam.rtsp if cam else ""))
        if src == "device" or src == "hik":
            return True
        path = (sel or {}).get("fallback_file") or (cam.fallback_file if cam else "")
        return bool(path) and Path(path).exists()

    def _update_source_label(self) -> None:
        self._source_desc = self.source_description()
        self.btn_source.setText(
            "源" if self._compact_topbar else f"视频源：{self._source_desc}")
        self.btn_source.setToolTip(self._source_desc)
        if self.station is not None:
            # 只更新引导页上的源描述，不能把正在显示的画面切回“尚未选择
            # 视频源”的引导页；否则运行中重选源会让监控画面直接消失。
            self.live_page.set_station_source(self.source_description())

    def choose_source(self, kind: str | None = None) -> bool:
        """打开「选择视频源」对话框；返回是否已确定一个可用的源。"""
        if self.station is None:
            QMessageBox.warning(self, "选择视频源", "尚未加载工位配置。")
            return False
        dialog = SourceDialog(vars(self.station.camera), self.calib, self)
        if kind == "file":
            dialog.rb_file.setChecked(True)
        elif kind == "camera":
            dialog.rb_cam.setChecked(True)
        elif kind == "rtsp":
            dialog.rb_rtsp.setChecked(True)
        elif kind == "hik":
            dialog.rb_hik.setChecked(True)
        dialog._sync_pages()
        if dialog.exec() != QDialog.Accepted:
            return False
        sel = dialog.selected()
        self.source_override = sel
        if sel.get("save"):
            cam = self.station.camera
            cam.source = sel["source"]
            cam.device_index = int(sel.get("device_index", 0))
            cam.rtsp = sel.get("rtsp", "")
            if "hik_serial" in sel:
                cam.hik_serial = str(sel.get("hik_serial") or "")
            if sel.get("fallback_file"):
                cam.fallback_file = sel["fallback_file"]
            if sel.get("width"):
                cam.width = int(sel["width"])
            if sel.get("height"):
                cam.height = int(sel["height"])
            try:
                self.store.save_station(self.station)
                self.store.mark_clean()
                saved = "，并存为该工位的默认视频源"
            except OSError as exc:
                saved = f"，但保存到工位失败：{exc}"
        else:
            saved = "（仅本次运行有效）"
        self._update_source_label()
        suffix = ("；检测仍在运行，新视频源将在下次开始检测时生效"
                  if self.engine is not None else "")
        self._log(f"视频源已设为 {self.source_description()}{saved}{suffix}")
        return True

    def use_station_source(self) -> None:
        """改用工位配置里存的视频源（清掉本次临时选择）。"""
        self.source_override = None
        self._update_source_label()
        self._log(f"已使用工位配置的视频源：{self.source_description()}")

    def _effective_station(self):
        """工位对象叠加本次临时选择的视频源，交给检测线程用。

        临时源只覆盖主相机；其他视角仍取工位配置。
        """
        if self.source_override is None or self.station is None:
            return self.station
        sel = self.source_override
        cams = list(self.station.camera_list())
        primary = self.station.primary_camera()
        cam = replace(primary,
                      source=sel.get("source", "file"),
                      device_index=int(sel.get("device_index", 0)),
                      rtsp=sel.get("rtsp", ""),
                      fallback_file=sel.get("fallback_file") or primary.fallback_file,
                      hik_serial=str(sel.get("hik_serial", primary.hik_serial) or ""),
                      width=int(sel.get("width") or primary.width),
                      height=int(sel.get("height") or primary.height))
        replaced = False
        for i, item in enumerate(cams):
            if str(item.id) == str(primary.id):
                cams[i] = cam
                replaced = True
                break
        if not replaced:
            cams.insert(0, cam)
        return replace(self.station, camera=cam, cameras=cams)

    # ================================================================ 引擎
    def start_engine(self) -> None:
        """开始检测：没选源就先让用户选，选了才真正启动。"""
        if self.station is None:
            return
        if self.recipe is None:
            self._log("没有可用的生产配方，无法开始检测", level="ERROR",
                      source="CONFIG", alarm=True)
            return
        if self.recipe.status != "active":
            label = {"draft": "草稿", "archived": "归档"}.get(
                str(self.recipe.status), str(self.recipe.status))
            self._log(f"配方 {self.recipe.id} 状态为「{label}」，不能开始检测；"
                      "请先在配方页改为「生效」并点「保存并应用」",
                      level="WARN", source="CONFIG")
            return
        if self.engine is not None:
            return                                   # 已在运行，开始键此时不可点
        page = getattr(self, "records_page", None)
        if (page is not None
                and callable(getattr(page, "is_importing", None))
                and page.is_importing()):
            QMessageBox.warning(
                self, "开始检测",
                "正在导入记录，请等导入完成后再开始检测。")
            return
        cal = self.calib
        if cal is not None and not any(
                g.rois for v in cal.views for g in v.groups):
            # 空标定强开必崩（空 quad reshape），直接拦住，不给“仍要开始”
            QMessageBox.critical(
                self, "无法开始检测",
                f"当前标定 {cal.id} 没有任何检测区域。\n\n"
                f"配置目录：{self.store.root.resolve()}\n\n"
                "这通常是启动时没有找到生产配置、生成了默认空配置。\n"
                "请用 SCOPE_HOME 指向已有工作区，或先在配置台完成标定。")
            self._log(
                f"标定 {cal.id} 里没有任何检测区域，已阻止开始检测；"
                f"配置目录 {self.store.root.resolve()}",
                level="ERROR", source="CONFIG", kind="empty_calib")
            return
        if not self._source_usable():
            self._log("还没有可用的视频源，请先选择视频文件或摄像头")
            if not self.choose_source():
                return
        issues = self.store.validate(self.station, self.recipe, self.calib)
        errors = [i for i in issues if i.level == "error"]
        if errors and not self._confirm_with_errors(errors):
            return
        copied = [i for i in issues
                  if i.level != "error" and "继承自" in str(i)]
        if copied and not errors:
            text = ("以下视角的检测区域是从其他视角复制的，尚未确认按本视角重画：\n\n"
                    + "\n".join(str(i) for i in copied[:6])
                    + "\n\n仍要开始检测吗？")
            if QMessageBox.warning(
                    self, "检测区域未重画", text,
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No) != QMessageBox.Yes:
                return
        self.stop_engine(wait=True)
        if self.engine is not None:
            self._log("上一次检测线程还在收尾，请稍后再开始…")
            return
        self.live_page.clear_alarms()
        self.live_page.reset_signals()
        if self.recipe_page is not None and self.recipe_page.has_unsaved():
            # 配方页改了没保存时，检测只会用已保存的那一版，这里必须说清楚
            self._log(f"注意：配方页有未保存修改，本次按已保存的 "
                      f"r{self.recipe.revision} 运行")
            self._on_alarm("warning", "配方页有未保存修改（本次按已保存版本运行）")
        station = self._effective_station()
        self.cycle_recorder.set_app_cfg(self.app_cfg)
        self.engine = DetectEngine(station, self.recipe, self.calib, self.app_cfg,
                                   clip_root=self.record_store.root)
        self.engine.ready.connect(self._on_engine_ready)
        self.engine.failed.connect(self._on_engine_failed)
        self.engine.alarmEvent.connect(self._on_alarm_event)
        self.engine.logLine.connect(self._on_engine_log)
        self.engine.clipEvent.connect(self._on_clip_event)
        self.engine.finishedCycle.connect(self._on_cycle_finished)
        self.engine.cycleDone.connect(self._on_cycle_summary)
        self.engine.cycleAborted.connect(self._on_cycle_summary)
        self.engine.manualConfirmResult.connect(self._on_manual_confirm_result)
        self._sync_records_identity()
        self.engine.set_display(**self.live_page.overlay_flags())
        self.engine.set_view(self.live_page.current_view())
        self.engine.loop = self.live_page.loop_box.isChecked()
        self._started_at = time.time()
        self._engine_started_ts = time.monotonic()
        self._last_snap_ts = 0.0
        self._stale_alert_ts = 0.0
        # 新一次运行从零开始：上一次运行留下的断流瞬时报警不再显示
        self._alarm_window_start = datetime.now().astimezone().isoformat(
            timespec="seconds")
        self._ack_transient_stale(self._alarm_window_start)
        if self.simplified_view is not None:
            try:
                self.simplified_view._refresh_alarms()
            except Exception:
                pass
        self._set_stream_state("waiting")
        self.engine.start()
        self._start_trigger_server()
        self.events.info(f"开始检测：{station.id} / {self.recipe.id}",
                         source="ENGINE", kind="run_start",
                         station=station.id, recipe=self.recipe.id)
        self.btn_run.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("暂停")
        self.btn_stop.setEnabled(True)
        self.live_page.btn_next_cycle.setEnabled(True)
        self._set_lamp(self.lamp_cam, "正在打开源…", theme.WARN)

    # ------------------------------------------------------------ 分件触发
    def _start_trigger_server(self) -> None:
        self._stop_trigger_server()
        if self.engine is None or self.engine.trigger_mode != "http":
            return
        cfg = self.app_cfg.get("cycle") or {}
        server = TriggerServer(
            str(cfg.get("http_host") or "127.0.0.1"),
            int(cfg.get("http_port") or 8765),
            str(cfg.get("http_token") or ""),
            on_start=self.engine.trigger_start,
            on_end=self.engine.trigger_end,
            status=self.engine.cycle_status)
        ok, message = server.start()
        if ok:
            self.trigger_server = server
            self._log(message, source="TRIGGER", kind="trigger_started")
            self.events.info(message, source="TRIGGER", kind="trigger_started")
        else:
            self._log(message, level="WARN", source="TRIGGER")
            self._on_alarm("warning", message, kind="trigger")
            try:
                self.engine.fallback_manual("HTTP 触发服务不可用")
            except Exception:
                pass

    def _stop_trigger_server(self) -> None:
        server, self.trigger_server = self.trigger_server, None
        if server is not None:
            try:
                server.stop()
            except Exception:
                pass

    def _confirm_with_errors(self, errors: list) -> bool:
        text = (f"配置目录：{self.store.root.resolve()}\n\n"
                "运行前检查发现下列问题：\n\n"
                + "\n".join(str(e) for e in errors[:8]))
        if len(errors) > 8:
            text += f"\n… 另有 {len(errors) - 8} 条"
        text += "\n\n仍要开始检测吗？"
        reply = QMessageBox.warning(self, "运行前检查", text,
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return reply == QMessageBox.Yes

    def pause_engine(self, value: bool) -> None:
        if self.engine is not None:
            self.engine.pause(value)
            self.btn_pause.setText("继续" if value else "暂停")

    def stop_engine(self, wait: bool = False) -> None:
        eng = self.engine
        if eng is None:
            return
        self._stop_trigger_server()
        eng.stop()
        self.btn_run.setEnabled(False)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        if wait:
            # 必须等线程真正退出再丢引用。以前 wait(3000) 超时后仍把
            # self.engine 置 None，QThread 还在跑就被 GC，Qt 会直接 abort
            # （表现为主页停止后去配置台试跑就闪退）。
            if eng.wait(5000):
                self.engine = None
                self._engine_idle_ui()
                try:
                    eng.deleteLater()
                except Exception:
                    pass
            else:
                self._log("检测线程仍在收尾，请稍候再开始…")
                try:
                    eng.finished.connect(lambda e=eng: self._on_engine_finished(e))
                except Exception:
                    pass
                if eng.isFinished():
                    self._on_engine_finished(eng)
            return
        try:
            eng.finished.connect(lambda e=eng: self._on_engine_finished(e))
        except Exception:
            pass
        if eng.isFinished():
            self._on_engine_finished(eng)

    def _on_engine_finished(self, eng) -> None:
        self._stop_trigger_server()
        if self.engine is eng:
            self.engine = None
            self._engine_idle_ui()
        try:
            eng.deleteLater()
        except Exception:
            pass

    def _engine_idle_ui(self) -> None:
        self._set_lamp(self.lamp_cam, "相机", theme.IDLE)
        self._set_lamp(self.lamp_track, "跟踪", theme.IDLE)
        self.btn_run.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_pause.setText("暂停")
        self.btn_stop.setEnabled(False)
        self.live_page.btn_next_cycle.setEnabled(False)
        self.clock.setText("00:00.0")
        self._clock_over = False
        self.clock.setProperty("over", False)
        try:
            self.sb_rec.setText("REC —")
        except Exception:
            pass
        self.clock.setStyleSheet(
            f"font-family:{theme.MONO};font-size:{theme.TYPE['clock']}px;"
            f"color:{theme.TEXT};")

    def _toggle_pause(self) -> None:
        if self.engine is None:
            return
        self.pause_engine(not self.engine.is_paused())

    def _on_engine_ready(self, info: dict) -> None:
        views = list(info.get("views") or [])
        if len(views) > 1:
            self.sb_source.setText(f"多相机 {len(views)} 路")
            self._set_lamp(self.lamp_cam, "相机已连接", theme.DONE)
            for v in views:
                size = v.get("size") or (0, 0)
                self._log(
                    f"视角 {v.get('id')} {v.get('name')} · {size[0]}×{size[1]} "
                    f"@ {float(v.get('fps') or 0):.1f}fps · "
                    f"工步 {','.join(v.get('assigned_steps') or []) or '仅显示'} · "
                    f"参考帧 #{v.get('ref_index')}", source="ENGINE", kind="camera")
                notes = list((v.get("camera") or {}).get("notes") or [])
                if notes:
                    self._log(f"视角 {v.get('id')} 参数未完全生效：" + "；".join(notes),
                              level="WARN", source="ENGINE", kind="camera")
            self._log(f"参考帧/检测区域：{info.get('roi')}", source="ENGINE")
            return
        self.sb_source.setText(f"源 {info['video']}  {info['size'][0]}×{info['size'][1]}"
                               f" @ {info['fps']:.1f}fps")
        self._set_lamp(self.lamp_cam, "相机已连接", theme.DONE)
        self._log(f"参考帧 #{info['ref_index']} · {info['roi']}", source="ENGINE")
        cam = info.get("camera") or {}
        notes = list(cam.get("notes") or [])
        if notes:
            self._log("相机参数未完全生效：" + "；".join(notes), level="WARN",
                      source="ENGINE", kind="camera")
            self._on_alarm("warning", "相机参数未完全生效：" + "；".join(notes[:3]),
                           "camera")
        elif cam.get("applied"):
            actual = cam.get("actual") or {}
            self._log(f"相机参数已下发：{actual.get('width')}×{actual.get('height')} "
                      f"@ {float(actual.get('fps') or 0):.1f}fps", source="ENGINE")

    def _on_engine_failed(self, message: str) -> None:
        self._set_lamp(self.lamp_cam, "相机异常", theme.BLOCK)
        self._log(message, level="ERROR", source="ENGINE", kind="engine_failed")
        self._on_alarm("critical", message, "engine")
        # 视频源打不开就回到选源引导页，让用户重选，而不是停在一片黑屏上
        self.stop_engine(wait=False)
        self.live_page.show_empty_state(self.source_description())

    def _alarm_enabled(self, kind: str) -> bool:
        alarm = self.app_cfg.get("alarm") or {}
        kind = str(kind or "")
        if kind == "cycle_over":
            return bool(alarm.get("cycle_over", True))
        if kind in ("step_over", "tolerance_ng"):
            return bool(alarm.get("step_over", True))
        if kind == "track_lost":
            return bool(alarm.get("track_lost", True))
        if kind in ("clip_failed", "clip_truncated"):
            return bool(alarm.get("clip_failed", True))
        if kind in ("disk_low", "storage_quota"):
            return bool(alarm.get("disk_low", True))
        return True

    def _on_alarm_event(self, entry: dict) -> None:
        self._on_alarm(str(entry.get("level") or "warning"),
                       str(entry.get("text") or ""),
                       str(entry.get("kind") or "engine"),
                       record_id=str(entry.get("record_id") or ""))

    def _on_alarm(self, level: str, text: str, kind: str = "app",
                  record_id: str = "") -> None:
        if not self._alarm_enabled(kind):
            return
        alarm_cfg = self.app_cfg.get("alarm") or {}
        cfg_key = (float(alarm_cfg.get("cooldown_s", 0.0) or 0.0),
                   float(alarm_cfg.get("repeat_notice_s", 30.0) or 0.0),
                   bool(alarm_cfg.get("critical_bypass", True)))
        throttle = getattr(self, "_ui_alarm_throttle", None)
        if throttle is None or getattr(self, "_ui_alarm_cfg", None) != cfg_key:
            throttle = AlarmThrottle(*cfg_key)
            self._ui_alarm_throttle = throttle
            self._ui_alarm_cfg = cfg_key
        if str(level) == "info":
            allow = True
        else:
            allow, _merged = throttle.allow(str(kind), time.monotonic(), level)
        if not allow:
            return
        self.live_page.add_alarm(level, text)
        ev_level = ("ERROR" if level == "critical" else
                    "WARN" if level == "warning" else "INFO")
        self.events.log(ev_level,
                        "ENGINE" if kind not in ("app", "ui") else "APP",
                        text, kind=kind, alarm=True,
                        station=(self.station.id if self.station else ""),
                        recipe=(self.recipe.id if self.recipe else ""),
                        record_id=record_id)
        if level in ("critical", "warning"):
            self._show_toast(text, level)
            if bool((self.app_cfg.get("alarm") or {}).get("sound", False)):
                try:
                    QApplication.beep()
                except Exception:
                    pass

    def _on_engine_log(self, text: str) -> None:
        self._log(text, source="ENGINE", kind="engine")

    def _on_clip_event(self, event: dict) -> None:
        """逐件录像写盘线程的状态回到主线程后刷新追溯页。"""
        status = str((event or {}).get("status") or "")
        token = str((event or {}).get("token") or "")
        if status == "saved":
            self._log(f"本件录像已保存：{event.get('file') or event.get('path')}",
                      source="RECORD", kind="clip_saved")
        elif status == "failed":
            text = f"本件录像失败：{event.get('error') or '未知错误'}"
            self._log(text, level="WARN", source="RECORD", kind="clip_failed")
            self._on_alarm("critical", text, "clip_failed")
        elif status == "truncated":
            text = f"本件录像达到大小/时长上限，已提前收尾：{token}"
            self._log(text, level="WARN", source="RECORD", kind="clip_truncated")
            self._on_alarm("warning", text, "clip_truncated")
        if token:
            fields = {"video_status": status or "unknown"}
            try:
                end_s = float((event or {}).get("end_s") or 0.0)
            except (TypeError, ValueError):
                end_s = 0.0
            if end_s > 0:
                fields["video_end_s"] = round(end_s, 3)
            for key in ("frames", "bytes", "encoder", "start_s", "duration_s",
                        "encode_ms_per_frame"):
                value = (event or {}).get(key)
                if value not in (None, ""):
                    name = "video_bytes" if key == "bytes" else f"video_{key}"
                    fields[name] = value
            if (event or {}).get("error"):
                fields["video_error"] = str(event.get("error"))
            cam_id = str((event or {}).get("camera_id") or "")
            try:
                if cam_id:
                    updated = self.record_store.update_record_video(
                        token, cam_id, fields)
                else:
                    updated = self.record_store.update_record(token, fields)
            except Exception:
                updated = False
            if not updated:
                self._pending_clip_fields[(token, cam_id)] = fields
        if token:
            try:
                self.records_page.on_clip_event(token, event)
            except Exception:
                pass

    def _on_cycle_summary(self, summary: dict) -> None:
        """引擎在检测线程里只组装摘要；这里落盘并刷新追溯页。"""
        data = dict(summary or {})
        signals = data.pop("signals", []) or []
        entry = self.cycle_recorder.save(
            data, signals, station=self.station, recipe=self.recipe,
            calib=self.calib)
        if entry is None:
            return
        rid = str(entry.get("id") or "")
        pending_keys = [k for k in list(self._pending_clip_fields)
                        if (k[0] if isinstance(k, tuple) else k) == rid]
        for key in pending_keys:
            fields = self._pending_clip_fields.pop(key, None)
            if not fields:
                continue
            try:
                if isinstance(key, tuple) and key[1]:
                    self.record_store.update_record_video(rid, key[1], fields)
                else:
                    self.record_store.update_record(rid, fields)
            except Exception:
                pass
        self._set_status_message(
            f"记录已保存 {entry.get('id')} · "
            f"{result_label(entry.get('result'))}", "OK")

    def _on_cycle_finished(self, summary: dict) -> None:
        self._log(f"本轮结束：{summary['frames']} 帧 / {summary['elapsed']:.1f}s "
                  f"/ {summary['fps']:.1f} FPS", source="ENGINE")

    def _on_view_changed(self, view: str) -> None:
        self.live_page.set_view(view)
        if self.engine is not None:
            self.engine.set_view(view)

    def _on_overlay_changed(self, flags: dict) -> None:
        if self.engine is not None:
            self.engine.set_display(**flags)

    def _on_loop_changed(self, value: bool) -> None:
        if self.engine is not None:
            self.engine.loop = value

    def _on_next_cycle(self) -> None:
        if self.engine is None:
            self._log("尚未开始检测，无法分件", level="WARN")
            return
        self.engine.next_cycle()
        self._log("已请求结束本件；下一帧开始新一件并重新建立基线",
                  source="ENGINE", kind="next_cycle")

    def _on_manual_confirm(self, step_id: str, parent=None) -> None:
        """操作员人工确认某工步完成：记录人/原因/时间并写入追溯。"""
        if not step_id:
            return
        if self.engine is None:
            self._log("尚未开始检测，不能人工确认工步", level="WARN")
            return
        step = next((s for s in (getattr(self._last_snap, "steps", []) or [])
                     if s.id == step_id), None)
        if step is None:
            self._log("人工确认失败：当前画面没有该工步状态", level="WARN")
            return
        if not step.enabled or step.status in ("ok", "skip") or step.tolerated:
            self._log(f"人工确认忽略：{step.name} 已完成或不可用", level="WARN")
            return
        ident = self.engine.cycle_identity()
        if ident.get("active"):
            operator = str(ident.get("operator") or "")
            shift = str(ident.get("shift") or "")
        else:
            operator = self._identity_operator
            shift = self._identity_shift
        dialog = ManualConfirmDialog(
            step.name, operator, shift, parent or self,
            operators=[{"id": e.id, "name": e.name, "active": e.active}
                       for e in self.roster.active_operators()],
            shifts=[{"id": e.id, "name": e.name, "active": e.active}
                    for e in self.roster.active_shifts()],
            reasons=[{"code": e.code, "label": e.label, "active": e.active}
                     for e in self.roster.active_reasons()])
        if dialog.exec() != QDialog.Accepted:
            return
        sel = dialog.selection()
        if self.engine is None:
            self._log("检测已停止，人工确认未提交", level="WARN")
            return
        request_id = self.engine.confirm_step(
            step_id, sel["reason"], sel["operator"], sel["shift"],
            operator_id=sel["operator_id"], shift_id=sel["shift_id"],
            reason_code=sel["reason_code"])
        if not request_id:
            self._log("人工确认提交失败", level="WARN")
            return
        suffix = " · ".join(
            x for x in (sel["operator"], sel["shift"], sel["reason"]) if x)
        self._log(f"已提交人工确认：{step.name}" + (f" · {suffix}" if suffix else "")
                  + "；等待下一帧确认结果",
                  source="ENGINE", kind="manual_confirm",
                  record_id=str(ident.get("record_id") or ""))

    def _on_manual_confirm_result(self, result: dict) -> None:
        """引擎在下一帧真正写入工步后回执；提交时不再假报成功。

        成功不再另发报警：引擎写入工步时已经用同一段文字发过一条
        ``alarmEvent``（报警中心）和一条 ``logLine``（日志页），这里再写
        会让一次确认在报警中心出现两条、铃铛计数翻倍。失败时引擎只写
        ``logLine``，所以由这里补一条 warning 报警。
        """
        if bool((result or {}).get("ok")):
            return
        name = str((result or {}).get("step_name") or
                   (result or {}).get("step_id") or "工步")
        message = str((result or {}).get("message") or "")
        record_id = str((result or {}).get("record_id") or "")
        text = f"人工确认未生效：{name}" + (f" · {message}" if message else "")
        self._on_alarm("warning", text, "manual_confirm", record_id=record_id)

    # ================================================================ 刷新
    def _set_stream_state(self, state: str, age: float = 0.0) -> None:
        """把“正在打开/实时/暂停/断流/已停止”同步到画面角标和状态灯。

        只在状态变化时改灯和写日志；秒数由 LivePage/VideoView 自己做整秒去重。
        """
        if state == self._stream_state:
            if state in ("stale", "stopped"):
                self.live_page.set_stream_state(state, age)
            return
        previous = self._stream_state
        self._stream_state = state
        self.live_page.set_stream_state(state, age)
        if state == "waiting":
            self._set_lamp(self.lamp_cam, "正在打开源…", theme.WARN)
        elif state == "live":
            self._set_lamp(self.lamp_cam, "相机已连接", theme.DONE)
            if previous == "stale":
                # 断流已恢复：把本次运行的瞬时断流报警自动确认，红色横幅随之消失
                keys = [alarm_key(e) for e in self._alarm_entries(5000)
                        if str(e.get("kind") or "") == "video_stale"
                        and str(e.get("ts") or "") >= self._alarm_window_start
                        and alarm_key(e) not in self._alarm_acked]
                if keys:
                    self._ack_alarms(keys)
                if self.simplified_view is not None:
                    try:
                        self.simplified_view._refresh_alarms()
                    except Exception:
                        pass
        elif state == "paused":
            self._set_lamp(self.lamp_cam, "已暂停", theme.WARN)
            self._set_lamp(self.lamp_track, "跟踪 —", theme.IDLE)
        elif state == "stale":
            self._set_lamp(self.lamp_cam, "无画面", theme.BLOCK)
            self._set_lamp(self.lamp_track, "跟踪 —", theme.IDLE)
            # 信号抖动时不要每次恢复/中断都刷一条事件和报警
            now = time.monotonic()
            if now - self._stale_alert_ts >= 10.0:
                self._stale_alert_ts = now
                # 只写一条 INFO 供状态栏/日志追溯；报警由 _on_alarm 统一写，
                # 避免同一次断流出现两条 WARN。
                self._log("视频信号中断：超过 1.5 秒没有新画面，正在自动重连相机",
                          level="INFO", source="ENGINE", kind="video_stale")
                self._on_alarm("warning", "视频信号中断，画面已停止更新；正在自动重连相机",
                               "video_stale")
        elif state == "stopped":
            self._set_lamp(self.lamp_cam, "相机", theme.IDLE)
            self._set_lamp(self.lamp_track, "跟踪", theme.IDLE)

    def _tick(self) -> None:
        t0 = time.perf_counter()
        self._ui_diag_snap_ms = 0.0
        self._ui_diag_has_snap = False
        try:
            self._tick_body()
        finally:
            self._ui_diag_log_tick(t0)

    def _ui_diag_log_tick(self, t0: float) -> None:
        """界面刷新耗时诊断：记录 tick 间隔/耗时、快照更新与视频 set/paint。"""
        if not self._ui_diag_enabled or self.engine is None:
            return
        try:
            if self._ui_diag_fh is None:
                d = Path("out") / "diag"
                d.mkdir(parents=True, exist_ok=True)
                p = d / f"ui_{self._ui_diag_stamp}.jsonl"
                self._ui_diag_fh = open(p, "w", encoding="utf-8",
                                        buffering=1)
                self._ui_diag_path = p
            now = time.perf_counter()
            gap = None
            if self._ui_last_tick0 is not None:
                gap = (t0 - self._ui_last_tick0) * 1000.0
            self._ui_last_tick0 = t0
            view = getattr(self.live_page, "view_raw", None)
            row = {
                "wall": datetime.now().isoformat(timespec="milliseconds"),
                "gap_ms": round(gap, 1) if gap is not None else None,
                "tick_ms": round((now - t0) * 1000.0, 1),
                "snap_ms": round(float(self._ui_diag_snap_ms or 0.0), 1),
                "has_snap": bool(self._ui_diag_has_snap),
                "set_ms": round(float(getattr(view, "last_set_ms", 0.0)
                                      or 0.0), 1),
                "paint_ms": round(float(getattr(view, "last_paint_ms", 0.0)
                                        or 0.0), 1),
            }
            self._ui_diag_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:                             # noqa: BLE001
            pass

    def _tick_body(self) -> None:
        self.sb_clock.setText(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        if self._studio_mode:
            self._refresh_studio_prod()
        now = time.monotonic()
        if self.engine is None:
            if self.live_page.is_showing_video():
                age = (now - self._last_snap_ts) if self._last_snap_ts > 0 else 0.0
                self._set_stream_state("stopped", age)
            return
        snap = self.engine.slot.take()
        if snap is None:
            age = (now - self._last_snap_ts) if self._last_snap_ts > 0 \
                else (now - self._engine_started_ts)
            if self.engine.is_paused():
                self._set_stream_state("paused", age)
            elif self._last_snap_ts <= 0:
                # 首帧前只显示“正在打开源”。打开失败由 engine.failed 报；
                # 不在这里提前判“断流”，避免启动慢的相机留下假报警。
                self._set_stream_state("waiting", age)
            elif age >= 1.5:
                self._set_stream_state("stale", age)
            return
        self._last_snap_ts = now
        self._set_stream_state("live")
        self._last_snap = snap
        t_snap = time.perf_counter()
        self.live_page.set_snapshot(snap)
        self._ui_diag_snap_ms = (time.perf_counter() - t_snap) * 1000.0
        self._ui_diag_has_snap = True
        if (self.simplified_view is not None
                and self._root_stack.currentWidget() is self.simplified_view):
            self.simplified_view.update_snapshot(snap)
        self.clock.setText(f"{snap.cycle_time:6.1f}s")
        limit = float((self.station.policy.cycle_timeout_s if self.station else 0) or 0)
        over = bool(limit and snap.cycle_time > limit)
        if over != self._clock_over:
            self._clock_over = over
            self.clock.setProperty("over", over)
            self.clock.setStyleSheet(
                f"font-family:{theme.MONO};font-size:{theme.TYPE['clock']}px;"
                f"color:{theme.WARN if over else theme.TEXT};")
        self.sb_fps.setText(f"FPS {snap.fps:4.1f}")
        self.sb_frames.setText(f"帧 {snap.frame_no}  画面 {snap.t:.1f}s")
        rec = "● REC" if snap.recording else "REC —"
        mode = {"manual": "人工", "http": "HTTP", "auto_empty": "空场",
                "flow": "流向"}.get(str(snap.trigger_mode),
                                    str(snap.trigger_mode))
        if str(snap.trigger_mode) == "flow":
            gate_label = {
                "no_ref": "缺少基准", "empty": "等待来料",
                "inbound": "来料中", "blocked": "方向异常",
                "arrived": "已到位", "leaving": "离开中",
                "error": "门控异常",
            }.get(str(getattr(snap, "gate_state", "") or ""), "")
            state = f" · {gate_label}" if gate_label else ""
        else:
            state = "" if snap.armed or snap.recording else " · 待触发"
        self.sb_rec.setText(f"{rec} · {mode}{state}")
        if snap.track_ok:
            self._set_lamp(self.lamp_track, f"跟踪 {snap.inliers}", theme.DONE)
        else:
            self._set_lamp(self.lamp_track, "跟踪丢失", theme.BLOCK)

    def _set_status_message(self, text: str, level: str = "INFO") -> None:
        """状态条消息按级别着色；长文本由 ElidedLabel 省略并保留 tooltip。"""
        color = {"ERROR": theme.BLOCK, "WARN": theme.WARN,
                 "OK": theme.DONE, "DEBUG": theme.DIM}.get(
                     str(level).upper(), theme.DIM)
        self.sb_msg.setStyleSheet(f"color:{color};")
        self.sb_msg.setText(str(text))

    def _log(self, text: str, level: str = "INFO", source: str = "APP",
             kind: str = "", alarm: bool = False, record_id: str = "") -> None:
        self._set_status_message(text, level)
        try:
            self.events.log(level, source, text, kind=kind, alarm=bool(alarm),
                            station=(self.station.id if self.station else ""),
                            recipe=(self.recipe.id if self.recipe else ""),
                            record_id=record_id)
        except Exception:
            pass

    # ================================================================ 检查
    def run_preflight(self) -> bool:
        """运行前检查：配置校验 + 关键项提示。"""
        if self.station is None:
            QMessageBox.warning(self, "运行前检查", "尚未加载工位配置。")
            return False
        issues = self.store.validate(self.station, self.recipe, self.calib)
        errors = [i for i in issues if i.level == "error"]
        warns = [i for i in issues if i.level != "error"]
        lines = []
        for issue in errors:
            lines.append("✕ " + str(issue))
        for issue in warns:
            lines.append("! " + str(issue))
        if not issues:
            lines.append("全部检查通过，可以开始检测。")
        text = f"工位 {self.station.id} · 配方 {self.recipe.id} v{self.recipe.version}\n\n"
        text += "\n".join(lines[:24])
        if len(lines) > 24:
            text += f"\n… 另有 {len(lines) - 24} 条"
        box = QMessageBox(self)
        box.setWindowTitle("运行前检查")
        box.setText(text)
        box.setIcon(QMessageBox.Critical if errors else
                    (QMessageBox.Warning if warns else QMessageBox.Information))
        box.setStandardButtons(QMessageBox.Ok)
        box.exec()
        for issue in issues[:6]:
            self._log(str(issue))
        return not errors

    # ================================================================ 热重载
    def _check_hot_reload(self) -> None:
        if not self.app_cfg.get("hot_reload", True):
            return
        changed = self.store.changed_files()
        if not changed:
            return
        names = ", ".join(os.path.basename(p) for p in changed[:3])
        was_running = self.engine is not None
        try:
            runtime_changed = self.load_configs(
                start=False, preserve_current=True, persist_binding=False)
        except Exception as exc:
            self._log(f"配置热重载失败：{exc}", level="ERROR",
                      source="CONFIG")
            return
        try:
            new_cfg = self.store.load_app()
            if new_cfg != self.app_cfg:
                self._apply_app_settings(new_cfg)
            if any(Path(p).name == "roster.json" for p in changed):
                self.roster = self.store.load_roster()
                self._sync_records_identity()
                if self.settings_page is not None:
                    self.settings_page.reload_roster_external()
                self._log("人员/班次/原因主数据已热重载",
                          source="CONFIG", kind="roster_reload")
        except Exception:
            pass
        if self.recipe_page is not None:
            self.recipe_page.reload_external()
        if was_running and runtime_changed:
            # apply_config 已经停掉了引擎；这里只提示，不自动重开
            self._log(f"配置已热重载（{names}），检测已停止；点「开始检测」按新参数继续")
            self._on_alarm("info", f"配置已热重载：{names}（检测已停止，需重新开始）")
        elif was_running:
            self._log(f"配置已变更（{names}），检测继续运行")
        else:
            self._log(f"配置已变更（{names}），已重新载入")

    # ================================================================ 收尾
    def closeEvent(self, event) -> None:                       # noqa: N802
        if self.simplified_view is not None:
            try:
                self.simplified_view.deactivate()
            except Exception:
                pass
        self._stop_trigger_server()
        if not self._confirm_page_discards():
            event.ignore()
            return
        try:
            self.app_cfg.setdefault("window", {})
            self.app_cfg["window"].update({
                "width": self.width(), "height": self.height(),
                "maximized": self.isMaximized()})
            live = self.app_cfg.setdefault("live", {})
            live["view"] = self.live_page.current_view()
            live.setdefault("overlay", {}).update(self.live_page.overlay_flags())
            self.store.save_app(self.app_cfg)
        except Exception:                                       # 存配置失败不影响退出
            pass
        if getattr(self, "studio_page", None) is not None:
            try:
                self.studio_page.shutdown()
            except Exception:
                pass
        for page in (getattr(self, "station_page", None),
                     getattr(self, "records_page", None),
                     getattr(self, "diagnostics_page", None)):
            if page is not None:
                try:
                    page.shutdown()
                except Exception:
                    pass
        self.stop_engine(wait=True)
        # 线程结束时 cycleDone/cycleAborted 是排队信号；wait() 阻塞了主线程，
        # 这里补一次事件分发，确保最后一轮的记录在关窗前真正落盘。
        try:
            QCoreApplication.processEvents()
        except Exception:
            pass
        try:
            self.events.flush()
        except Exception:
            pass
        if self.engine is not None:
            # 线程还在收尾：先别销毁窗口/QThread，等 finished 再关。
            event.ignore()
            if not getattr(self, "_close_pending", False):
                self._close_pending = True
                try:
                    self.engine.finished.connect(self._close_after_engine)
                except Exception:
                    self._close_pending = False
            return
        super().closeEvent(event)
        try:
            self.events.close()
        except Exception:
            pass

    def _close_after_engine(self) -> None:
        self._close_pending = False
        self.close()

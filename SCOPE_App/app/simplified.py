"""精简值守模式：全屏只看视频、工步和报警。

用于线上值班。保留运行控制、报警确认和人工确认工步；配方/参数/追溯等
配置入口全部隐藏。入口是主窗口顶栏的普通「精简」按钮，退出不需要权限。
"""
from __future__ import annotations

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QProgressBar,
                               QPushButton, QVBoxLayout, QWidget)

from . import theme
from .dialogs.alarm_center import AlarmCenterDialog
from .dialogs.log_popup import LogPopupDialog
from .services.alarms import alarm_key, is_alarm
from .widgets.common import ElidedLabel, StepConfirmButton
from .widgets.video_view import VideoView

STATUS_TEXT = {"wait": "WAIT", "ing": "ING", "ok": "OK", "ng": "NG",
               "skip": "停用"}
STATUS_ROLE = {"wait": "wait", "ing": "ing", "ok": "ok", "ng": "ng",
               "skip": "skip"}


class SimpleStepRow(QFrame):
    clicked = Signal(str)

    def __init__(self, view, parent=None) -> None:
        super().__init__(parent)
        self.step_id = str(view.id)
        self.seq = 0
        self.enabled = bool(view.enabled)
        self.setCursor(Qt.PointingHandCursor)
        self.setObjectName("SimpleStep")
        self._selected = False
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 9, 8, 8)
        root.setSpacing(5)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)
        self.no = QLabel("")
        self.no.setFixedWidth(24)
        self.no.setStyleSheet(
            f"color:{theme.TEXT};font-family:{theme.MONO};font-size:{theme.TYPE['touchTitle']}px;"
            "font-weight:600;")
        self.badge = QLabel("")
        self.badge.setAlignment(Qt.AlignCenter)
        self.badge.setMinimumWidth(52)
        self.name = ElidedLabel(view.name)
        self.name.setStyleSheet(
            f"color:{theme.TEXT};font-size:{theme.TYPE['touchTitle']}px;background:transparent;")
        self.pct = QLabel("")
        self.pct.setStyleSheet(
            f"color:{theme.DIM};font-family:{theme.MONO};font-size:{theme.TYPE['touchBody']}px;"
            "background:transparent;")
        self.pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.pct.setFixedWidth(54)
        top.addWidget(self.no)
        top.addWidget(self.badge)
        top.addWidget(self.name, 1)
        top.addWidget(self.pct)
        root.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(7)
        root.addWidget(self.bar)
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet(
            f"color:{theme.DIM};font-size:{theme.TYPE['touchHint']}px;background:transparent;")
        root.addWidget(self.detail)

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        bg = "#EAF2FF" if selected else theme.PANEL
        self.setStyleSheet(
            f"QFrame#SimpleStep{{background:{bg};"
            f"border-bottom:1px solid {theme.LINE};"
            f"{'border-left:3px solid ' + theme.ACCENT + ';' if selected else ''}}}")

    def update_view(self, view) -> None:
        if not view.enabled:
            text, role, color = "停用", "skip", theme.IDLE
        elif view.tolerated:
            text, role, color = "延后完成", "warn", theme.WARN
        elif view.late:
            text, role, color = "补做", "late", theme.WARN
        else:
            text = STATUS_TEXT.get(view.status, "WAIT")
            role = STATUS_ROLE.get(view.status, "wait")
            color = theme.STATUS_COLORS.get(view.status, theme.IDLE)
        self.badge.setText(text)
        self.badge.setStyleSheet(theme.badge_qss(role) + f"font-size:{theme.TYPE['touchBadge']}px;")
        pct = int(max(0.0, min(1.0, view.progress)) * 100)
        self.pct.setText("—" if not view.enabled else
                         ("NG" if view.tolerated else f"{pct}%"))
        self.bar.setValue(pct)
        self.bar.setStyleSheet(
            f"QProgressBar::chunk{{background:{color};border-radius:3px;}}")
        self.name.setStyleSheet(
            f"color:{theme.TEXT if view.enabled else theme.DIM};"
            f"font-size:{theme.TYPE['touchTitle']}px;background:transparent;")
        detail = str(view.detail or "")
        if getattr(view, "manual", False):
            bits = ["人工确认"]
            if view.manual_by:
                bits.append(str(view.manual_by))
            if view.manual_shift:
                bits.append(str(view.manual_shift))
            if view.manual_reason:
                bits.append(str(view.manual_reason))
            detail = " · ".join(bits)
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))

    def mousePressEvent(self, event) -> None:                  # noqa: N802
        self.clicked.emit(self.step_id)
        super().mousePressEvent(event)


class SimplifiedView(QWidget):
    """线上值守视图：只保留视频、工步、报警，嵌在主窗口里切换。"""

    exitRequested = Signal()

    def __init__(self, main, parent=None) -> None:
        super().__init__(parent)
        self.main = main
        self.rows: dict[str, SimpleStepRow] = {}
        self.selected_id = ""
        self._alarm_keys: list[str] = []
        self._active = False
        self.setObjectName("SimpleRoot")
        self.setStyleSheet(self._style())
        self._build_ui()
        self._refresh_alarms()
        self.main.events.added.connect(self._on_event)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._sync_controls)

    def activate(self) -> None:
        self._active = True
        self._timer.start(300)
        self._refresh_alarms()
        if self.main._last_snap is not None:
            self.update_snapshot(self.main._last_snap)
        self._sync_controls()

    def deactivate(self) -> None:
        self._active = False
        self._timer.stop()

    # ------------------------------------------------------------ UI
    def _style(self) -> str:
        return f"""
        #SimpleRoot {{ background:{theme.BG}; }}
        #SimpleTopBar {{ background:{theme.PANEL2}; border-bottom:1px solid {theme.LINE}; }}
        #SimpleTopBar QLabel {{ background:transparent; }}
        #SimpleTitle {{ font-size:{theme.TYPE['touchTitle']}px; color:{theme.TEXT}; }}
        #SimpleClock {{ font-family:{theme.MONO}; font-size:{theme.TYPE['display']}px; color:{theme.TEXT}; }}
        #SimpleMode {{ color:{theme.ACCENT}; background:#E8F0FF; border-radius:11px;
                       padding:3px 10px; font-size:{theme.TYPE['touchBadge']}px; }}
        #SimpleCard {{ background:{theme.PANEL}; border:1px solid {theme.LINE};
                       border-radius:8px; }}
        #SimpleCardTitle {{ font-size:{theme.TYPE['touchTitle']}px; font-weight:600; color:{theme.TEXT}; }}
        #SimpleHint {{ color:{theme.DIM}; font-size:{theme.TYPE['touchHint']}px; }}
        QPushButton#SimpleRun {{ background:{theme.ACCENT}; border:1px solid {theme.ACCENT};
                                 color:#fff; font-size:{theme.TYPE['touchBody']}px; min-height:34px; }}
        QPushButton#SimpleCtl {{ background:{theme.PANEL}; border:1px solid {theme.LINE2};
                                 color:{theme.TEXT}; font-size:{theme.TYPE['touchBody']}px; min-height:34px; }}
        QPushButton#SimpleManual {{ background:{theme.ACCENT}; border:1px solid {theme.ACCENT};
                                    color:#fff; font-size:{theme.TYPE['touchTitle']}px; min-height:46px; }}
        QPushButton#SimpleManual:disabled {{ background:{theme.DISABLED_BG};
                                             border-color:{theme.LINE}; color:{theme.DISABLED_FG}; }}
        QPushButton#SimpleExit {{ background:{theme.PANEL}; border:1px solid {theme.LINE2};
                                  color:{theme.DIM}; font-size:{theme.TYPE['touchHint']}px; min-height:34px; }}
        QListWidget#SimpleAlarms {{ background:{theme.PANEL}; border:none;
                                    font-size:{theme.TYPE['touchBody']}px; }}
        #SimpleBanner {{ background:#B91C1C; color:#fff; border-radius:6px;
                         font-size:{theme.TYPE['touchBody']}px; padding:9px 11px; }}
        """

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_topbar())

        body = QWidget()
        h = QHBoxLayout(body)
        h.setContentsMargins(8, 8, 8, 8)
        h.setSpacing(8)

        video_host = QWidget()
        grid = QGridLayout(video_host)
        grid.setContentsMargins(0, 0, 0, 0)
        self.video = VideoView("等待开始检测…")
        grid.addWidget(self.video, 0, 0)
        self.banner = QLabel("", video_host)
        self.banner.setObjectName("SimpleBanner")
        self.banner.setWordWrap(True)
        self.banner.hide()
        grid.addWidget(self.banner, 0, 0, Qt.AlignBottom | Qt.AlignHCenter)
        h.addWidget(video_host, 1)

        side = QWidget()
        side.setFixedWidth(400)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(8)
        sv.addWidget(self._build_steps(), 1)
        sv.addWidget(self._build_alarms())
        h.addWidget(side)
        root.addWidget(body, 1)
        root.addWidget(self._build_statusbar())

    def _build_topbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("SimpleTopBar")
        bar.setFixedHeight(70)
        h = QHBoxLayout(bar)
        h.setContentsMargins(14, 8, 14, 8)
        h.setSpacing(10)
        logo = QLabel("SCOPE")
        logo.setObjectName("LogoAccent")
        h.addWidget(logo)
        self.lbl_title = QLabel("")
        self.lbl_title.setObjectName("SimpleTitle")
        h.addWidget(self.lbl_title)
        mode = QLabel("精简值守")
        mode.setObjectName("SimpleMode")
        h.addWidget(mode)
        h.addStretch(1)
        self.lbl_clock = QLabel("00:00.0")
        self.lbl_clock.setObjectName("SimpleClock")
        h.addWidget(self.lbl_clock)
        h.addSpacing(8)
        self.btn_run = QPushButton("开始")
        self.btn_run.setObjectName("SimpleRun")
        self.btn_run.setFixedWidth(72)
        self.btn_run.clicked.connect(self.main.start_engine)
        self.btn_pause = QPushButton("暂停")
        self.btn_pause.setObjectName("SimpleCtl")
        self.btn_pause.setFixedWidth(72)
        self.btn_pause.clicked.connect(self.main._toggle_pause)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("SimpleCtl")
        self.btn_stop.setFixedWidth(72)
        self.btn_stop.clicked.connect(lambda: self.main.stop_engine(wait=False))
        for btn in (self.btn_run, self.btn_pause, self.btn_stop):
            h.addWidget(btn)
        self.btn_bell = QPushButton("🔔")
        self.btn_bell.setObjectName("SimpleCtl")
        self.btn_bell.setFixedWidth(58)
        self.btn_bell.setToolTip("打开报警中心")
        self.btn_bell.clicked.connect(self._open_alarm_center)
        h.addWidget(self.btn_bell)
        self.btn_exit = QPushButton("退出精简")
        self.btn_exit.setObjectName("SimpleExit")
        self.btn_exit.clicked.connect(self.exitRequested.emit)
        h.addWidget(self.btn_exit)
        return bar

    def _build_steps(self) -> QWidget:
        card = QFrame()
        card.setObjectName("SimpleCard")
        v = QVBoxLayout(card)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(6)
        head = QHBoxLayout()
        title = QLabel("工步")
        title.setObjectName("SimpleCardTitle")
        self.lbl_step_count = QLabel("0 / 0")
        self.lbl_step_count.setObjectName("SimpleHint")
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(self.lbl_step_count)
        v.addLayout(head)
        self.steps_host = QWidget()
        self.steps_layout = QVBoxLayout(self.steps_host)
        self.steps_layout.setContentsMargins(0, 0, 0, 0)
        self.steps_layout.setSpacing(0)
        v.addWidget(self.steps_host, 1)
        self.btn_manual = StepConfirmButton()
        self.btn_manual.setObjectName("SimpleManual")
        self.btn_manual.setEnabled(False)
        self.btn_manual.clicked.connect(self._manual_confirm)
        v.addWidget(self.btn_manual)
        return card

    def _build_alarms(self) -> QWidget:
        card = QFrame()
        card.setObjectName("SimpleCard")
        card.setMinimumHeight(170)
        v = QVBoxLayout(card)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(6)
        head = QHBoxLayout()
        title = QLabel("报警")
        title.setObjectName("SimpleCardTitle")
        self.lbl_alarm_count = QLabel("0 条")
        self.lbl_alarm_count.setObjectName("SimpleHint")
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(self.lbl_alarm_count)
        v.addLayout(head)
        self.alarm_list = QListWidget()
        self.alarm_list.setObjectName("SimpleAlarms")
        self.alarm_list.setFrameShape(QListWidget.NoFrame)
        v.addWidget(self.alarm_list, 1)
        row = QHBoxLayout()
        self.btn_ack = QPushButton("确认选中")
        self.btn_ack.setObjectName("SimpleCtl")
        self.btn_ack.clicked.connect(self._ack_selected)
        self.btn_ack_all = QPushButton("全部确认")
        self.btn_ack_all.setObjectName("SimpleCtl")
        self.btn_ack_all.clicked.connect(self._ack_all)
        btn_center = QPushButton("报警中心")
        btn_center.setObjectName("SimpleCtl")
        btn_center.clicked.connect(self._open_alarm_center)
        row.addWidget(self.btn_ack)
        row.addWidget(self.btn_ack_all)
        row.addWidget(btn_center)
        v.addLayout(row)
        return card

    def _build_statusbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("StatusBar")
        bar.setFixedHeight(28)
        h = QHBoxLayout(bar)
        h.setContentsMargins(14, 0, 14, 0)
        h.setSpacing(16)
        self.lbl_source = QLabel("未连接")
        self.lbl_fps = QLabel("FPS —")
        self.lbl_rec = QLabel("REC —")
        self.lbl_msg = QLabel("")
        for widget in (self.lbl_source, self.lbl_fps, self.lbl_rec, self.lbl_msg):
            h.addWidget(widget)
        h.addStretch(1)
        self.lbl_wall = QLabel("")
        h.addWidget(self.lbl_wall)
        return bar

    # ------------------------------------------------------------ 数据
    def update_snapshot(self, snap) -> None:
        if snap is None:
            return
        self.video.show()
        self.video.set_frame(snap.canvas)
        self.lbl_clock.setText(f"{snap.cycle_time:6.1f}s")
        done = sum(1 for s in snap.steps if s.status == "ok")
        total = sum(1 for s in snap.steps if s.enabled)
        self.lbl_step_count.setText(f"{done} / {total}")
        ids = [s.id for s in snap.steps]
        if ids != list(self.rows.keys()):
            self._rebuild_steps(snap.steps)
        for view in snap.steps:
            row = self.rows.get(view.id)
            if row is not None:
                row.update_view(view)
        selected = next((s for s in snap.steps if s.id == self.selected_id), None)
        if selected is None or selected.status in ("ok", "skip") or selected.tolerated:
            current = next((s.id for s in snap.steps
                            if s.enabled and s.status == "ing"), "")
            if current:
                self._select_step(current)
        self._sync_manual()
        self.lbl_fps.setText(f"FPS {snap.fps:4.1f}")
        rec = "● REC" if snap.recording else "REC —"
        if str(getattr(snap, "trigger_mode", "")) == "flow":
            label = {
                "no_ref": "缺少基准", "empty": "等待来料",
                "inbound": "来料中", "blocked": "方向异常",
                "arrived": "已到位", "leaving": "离开中",
                "error": "门控异常",
            }.get(str(getattr(snap, "gate_state", "") or ""), "")
            if label:
                rec += f" · {label}"
        self.lbl_rec.setText(rec)
        self._sync_controls()

    def _rebuild_steps(self, views) -> None:
        while self.steps_layout.count():
            item = self.steps_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.rows.clear()
        for index, view in enumerate(views, start=1):
            row = SimpleStepRow(view)
            row.seq = index
            row.no.setText(str(index))
            row.clicked.connect(self._select_step)
            self.steps_layout.addWidget(row)
            self.rows[view.id] = row
        self.steps_layout.addStretch(1)
        if self.selected_id not in self.rows:
            self.selected_id = ""
            for row in self.rows.values():
                row.set_selected(False)
            self.btn_manual.set_step(0)
            self.btn_manual.setEnabled(False)

    def _select_step(self, step_id: str) -> None:
        self.selected_id = str(step_id)
        for sid, row in self.rows.items():
            row.set_selected(sid == self.selected_id)
        row = self.rows.get(self.selected_id)
        if row is not None:
            self.btn_manual.set_step(row.seq)
            self.btn_manual.setEnabled(self.main.engine is not None)
        else:
            self.btn_manual.set_step(0)
            self.btn_manual.setEnabled(False)
        self._sync_manual()

    def _sync_manual(self) -> None:
        row = self.rows.get(self.selected_id)
        allowed = False
        if row is not None:
            view = self.main._last_snap
            step = next((s for s in (getattr(view, "steps", []) or [])
                         if s.id == self.selected_id), None)
            if step is not None:
                allowed = (step.enabled and step.status not in ("ok", "skip")
                           and not step.tolerated)
        self.btn_manual.setEnabled(allowed and self.main.engine is not None)

    def _manual_confirm(self) -> None:
        if self.selected_id:
            self.main._on_manual_confirm(self.selected_id, parent=self)

    def _sync_controls(self) -> None:
        engine = self.main.engine
        source_ok = False
        try:
            source_ok = bool(self.main._source_usable())
        except Exception:
            source_ok = False
        self.btn_run.setEnabled(engine is None and source_ok)
        self.btn_run.setToolTip(
            "开始检测" if source_ok else "请先在主界面选择视频源")
        self.btn_pause.setEnabled(engine is not None)
        self.btn_stop.setEnabled(engine is not None)
        self.btn_pause.setText("继续" if engine is not None and engine.is_paused()
                               else "暂停")
        station = getattr(self.main, "station", None)
        recipe = getattr(self.main, "recipe", None)
        if station is not None and recipe is not None:
            self.lbl_title.setText(
                f"{station.id} {station.name} · {recipe.id} v{recipe.version} "
                f"r{recipe.revision}")
        else:
            self.lbl_title.setText("未加载工位/配方")
        self.lbl_wall.setText("")
        from datetime import datetime
        self.lbl_wall.setText(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self._sync_manual()

    # ------------------------------------------------------------ 报警
    def _on_event(self, entry: dict) -> None:
        if self._active and is_alarm(entry):
            self._refresh_alarms()

    def _refresh_alarms(self) -> None:
        if not hasattr(self, "alarm_list"):
            return
        window = str(getattr(self.main, "_alarm_window_start", "") or "")
        entries = [e for e in self.main._alarm_entries(80)
                   if not window or str(e.get("ts") or "") >= window]
        acked = self.main._alarm_acked
        self.alarm_list.clear()
        self._alarm_keys = []
        unread = 0
        for entry in entries:
            key = alarm_key(entry)
            self._alarm_keys.append(key)
            is_acked = key in acked
            if not is_acked:
                unread += 1
            text = (f"{str(entry.get('ts') or '')[11:19]}  "
                    f"[{entry.get('level', '')}] {entry.get('text', '')}")
            item = QListWidgetItem(("✓ " if is_acked else "● ") + text)
            item.setData(Qt.UserRole, key)
            item.setForeground(QColor(theme.DIM) if is_acked else
                               QColor(theme.WARN if entry.get("level") == "WARN"
                                      else theme.BLOCK))
            self.alarm_list.addItem(item)
        self.lbl_alarm_count.setText(f"{unread} 未确认")
        self.btn_bell.setText(f"🔔 {unread}" if unread else "🔔")
        self.banner.setVisible(bool(unread))
        if unread:
            latest = next(e for e in entries
                          if alarm_key(e) not in acked)
            self.banner.setText(
                f"⚠ {latest.get('level', '')} · {latest.get('text', '')}")

    def _ack_selected(self) -> None:
        items = self.alarm_list.selectedItems()
        keys = [str(item.data(Qt.UserRole)) for item in items if item.data(Qt.UserRole)]
        if keys:
            self.main._ack_alarms(keys)
            self._refresh_alarms()

    def _ack_all(self) -> None:
        keys = [k for k in self._alarm_keys
                if k not in self.main._alarm_acked]
        if keys:
            self.main._ack_alarms(keys)
            self._refresh_alarms()

    def _open_alarm_center(self) -> None:
        dialog = AlarmCenterDialog(
            self.main._alarm_entries(200), self.main._alarm_acked,
            on_ack=self.main._ack_alarms, parent=self,
            on_logs=lambda: LogPopupDialog(self.main.events, dialog).exec())
        dialog.exec()
        self._refresh_alarms()
        if dialog.open_logs:
            # 兼容没有 on_logs 回调的旧路径；正常不会走到这里
            LogPopupDialog(self.main.events, self).exec()

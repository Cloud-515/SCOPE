"""日志与事件页：结构化事件过滤、实时 tail、崩溃日志查看。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget,
                               QMessageBox, QPlainTextEdit, QPushButton,
                               QTabWidget, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from .. import theme
from ..services.alarms import is_alarm
from ..services.events import LEVELS, SOURCES, EventBus
from .base import PageBase

LEVEL_COLORS = {"DEBUG": theme.DIM, "INFO": theme.TEXT,
                "WARN": theme.WARN, "ERROR": theme.BLOCK}


class LogsPage(PageBase):
    """事件日志 + 崩溃日志。"""

    MAX_ROWS = 2000

    def __init__(self, events: EventBus, parent=None) -> None:
        super().__init__(parent)
        self.events = events
        self._rows: list[dict] = []
        self._build_ui()
        self.events.added.connect(self._on_event)
        self.refresh()
        self.refresh_crash()

    # ------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_events(), "事件")
        self.tabs.addTab(self._build_crash(), "崩溃日志")
        root.addWidget(self.tabs, 1)
        self.help = QLabel(
            "DEBUG=调试 · INFO=正常操作 · WARN=异常/需关注 · ERROR=失败；"
            "只有“报警=是”的事件进入报警中心与精简横幅。")
        self.help.setWordWrap(True)
        self.help.setProperty("role", "dim")
        root.addWidget(self.help)
        self.status = QLabel("事件按天写入 logs/events-YYYYMMDD.jsonl")
        self.status.setProperty("role", "dim")
        root.addWidget(self.status)

    def _build_events(self) -> QWidget:
        host = QWidget()
        v = QVBoxLayout(host)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        bar = QHBoxLayout()
        self.cb_level = QComboBox()
        self.cb_level.addItem("全部级别", "")
        for level in LEVELS:
            self.cb_level.addItem(level, level)
        self.cb_source = QComboBox()
        self.cb_source.addItem("全部来源", "")
        for source in SOURCES:
            self.cb_source.addItem(source, source)
        self.cb_days = QComboBox()
        for days in (1, 7, 30):
            self.cb_days.addItem(f"最近 {days} 天", days)
        self.cb_days.setCurrentIndex(1)
        self.ed_query = QLineEdit()
        self.ed_query.setPlaceholderText("关键字（文案/工位/记录 id）")
        self.ck_tail = QCheckBox("实时 tail")
        self.ck_tail.setChecked(True)
        btn_refresh = QPushButton("刷新")
        btn_refresh.clicked.connect(self.refresh)
        btn_export = QPushButton("导出 CSV")
        btn_export.clicked.connect(self._export)
        btn_open = QPushButton("打开日志目录")
        btn_open.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.events.root))))
        btn_clear = QPushButton("清空今日")
        btn_clear.setProperty("role", "danger")
        btn_clear.clicked.connect(self._clear)
        for widget in (self.cb_level, self.cb_source, self.cb_days,
                       self.ed_query, self.ck_tail,
                       btn_refresh, btn_export, btn_open, btn_clear):
            bar.addWidget(widget)
        bar.addStretch(1)
        v.addLayout(bar)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["时间", "级别", "来源", "类型", "内容", "报警"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(False)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 190)
        self.table.setColumnWidth(1, 64)
        self.table.setColumnWidth(2, 78)
        self.table.setColumnWidth(3, 120)
        self.table.setColumnWidth(5, 52)
        self.table.itemSelectionChanged.connect(self._show_detail)
        v.addWidget(self.table, 1)

        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(110)
        self.detail.setPlaceholderText("选中一条事件查看完整字段")
        v.addWidget(self.detail)

        for widget in (self.cb_level, self.cb_source):
            widget.currentIndexChanged.connect(self.refresh)
        self.cb_days.currentIndexChanged.connect(self._reload_history)
        self.ed_query.textChanged.connect(self.refresh)
        return host

    def _reload_history(self, *_args) -> None:
        days = int(self.cb_days.currentData() or 7)
        self.events.reload_history(days)
        self.refresh()

    def _build_crash(self) -> QWidget:
        host = QWidget()
        v = QVBoxLayout(host)
        v.setContentsMargins(0, 0, 0, 0)
        self.crash_list = QListWidget()
        self.crash_list.itemSelectionChanged.connect(self._show_crash)
        v.addWidget(self.crash_list, 1)
        bar = QHBoxLayout()
        btn_refresh = QPushButton("刷新")
        btn_refresh.clicked.connect(self.refresh_crash)
        btn_open = QPushButton("打开文件")
        btn_open.clicked.connect(self._open_crash)
        bar.addWidget(btn_refresh)
        bar.addWidget(btn_open)
        bar.addStretch(1)
        v.addLayout(bar)
        self.crash_view = QPlainTextEdit()
        self.crash_view.setReadOnly(True)
        self.crash_view.setMaximumHeight(180)
        v.addWidget(self.crash_view)
        return host

    # ------------------------------------------------------------ 事件
    def _match(self, entry: dict) -> bool:
        level = str(self.cb_level.currentData() or "")
        source = str(self.cb_source.currentData() or "")
        query = self.ed_query.text().strip().lower()
        if level and str(entry.get("level")) != level:
            return False
        if source and str(entry.get("source")) != source:
            return False
        if query:
            text = " ".join(str(entry.get(k, "")) for k in
                            ("text", "station", "recipe", "record_id", "detail",
                             "source", "kind")).lower()
            if query not in text:
                return False
        return True

    def refresh(self) -> None:
        entries = self.events.recent(limit=self.MAX_ROWS)
        self._rows = [e for e in reversed(entries) if self._match(e)]
        self.table.setRowCount(0)
        for entry in self._rows:
            self._append_row(entry)
        self.status.setText(
            f"显示 {len(self._rows)} 条 / 最近 {self.events.history_days} 天共 "
            f"{len(self.events.all_items())} 条")

    def _append_row(self, entry: dict) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        values = (str(entry.get("ts", ""))[11:23], str(entry.get("level", "")),
                  str(entry.get("source", "")), str(entry.get("kind", "")),
                  str(entry.get("text", "")),
                  "是" if is_alarm(entry) else "")
        for col, text in enumerate(values):
            item = QTableWidgetItem(text)
            if col == 1:
                item.setForeground(QColor(LEVEL_COLORS.get(text, theme.TEXT)))
            elif col == 5:
                item.setForeground(QColor(theme.BLOCK if text == "是" else theme.DIM))
            if col == 4:
                item.setToolTip(text)
            item.setData(Qt.UserRole, entry)
            self.table.setItem(row, col, item)
        while self.table.rowCount() > self.MAX_ROWS:
            self.table.removeRow(0)

    def _on_event(self, entry: dict) -> None:
        if not self.ck_tail.isChecked() or not self._match(entry):
            return
        self._rows.append(entry)
        self._append_row(entry)
        if len(self._rows) > self.MAX_ROWS:
            self._rows = self._rows[-self.MAX_ROWS:]
        self.table.scrollToBottom()

    def _show_detail(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        item = self.table.item(rows[0].row(), 0)
        entry = item.data(Qt.UserRole) if item is not None else None
        if not entry:
            return
        lines = []
        for key, value in entry.items():
            lines.append(f"{key}: {value}")
        self.detail.setPlainText("\n".join(lines))

    def _export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "导出事件日志",
                                              "logs_export.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            self.events.export_csv(path, self._rows)
        except OSError as exc:
            QMessageBox.critical(self, "导出日志", f"写入失败：{exc}")
            return
        self.status.setText(f"已导出 {path}")

    def _clear(self) -> None:
        if QMessageBox.question(
                self, "清空日志",
                "清空内存事件并删除今天的 events-*.jsonl？此操作不可撤销。",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.events.clear(delete_file=True)
        # 今天的文件删掉后，把历史（昨天及更早）重新装载，避免“清空今日”
        # 顺手把当前进程里已经加载的历史也清空。
        self.events.reload_history(int(self.cb_days.currentData() or 7))
        self._rows = []
        self.table.setRowCount(0)
        self.detail.clear()
        self.refresh()
        self.status.setText("今日事件已清空")

    # ------------------------------------------------------------ 崩溃日志
    def refresh_crash(self) -> None:
        self.crash_list.clear()
        root = Path(self.events.root)
        try:
            paths = sorted(root.glob("*_crash_*.log"),
                           key=lambda p: p.stat().st_mtime, reverse=True)
        except OSError:
            paths = []
        for path in paths:
            self.crash_list.addItem(path.name)
            self.crash_list.item(self.crash_list.count() - 1).setData(
                Qt.UserRole, str(path))

    def _show_crash(self) -> None:
        item = self.crash_list.currentItem()
        if item is None:
            return
        path = Path(str(item.data(Qt.UserRole)))
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            text = f"读取失败：{exc}"
        self.crash_view.setPlainText(text[-20000:])

    def _open_crash(self) -> None:
        item = self.crash_list.currentItem()
        if item is None:
            return
        path = Path(str(item.data(Qt.UserRole)))
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    # ------------------------------------------------------------ 生命周期
    def on_show(self) -> None:
        self.refresh()
        self.refresh_crash()

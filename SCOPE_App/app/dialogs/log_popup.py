"""精简值守用的日志弹窗：不退出精简、不切回普通模式。"""
from __future__ import annotations

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QPlainTextEdit,
                               QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout)

from .. import theme
from ..services.alarms import is_alarm
from ..services.events import LEVELS, EventBus

LEVEL_COLORS = {"DEBUG": theme.DIM, "INFO": theme.TEXT,
                "WARN": theme.WARN, "ERROR": theme.BLOCK}


class LogPopupDialog(QDialog):
    """只读日志窗口：级别/来源/关键字过滤 + 实时 tail。"""

    MAX_ROWS = 2000

    def __init__(self, events: EventBus, parent=None) -> None:
        super().__init__(parent)
        self.events = events
        self.setWindowTitle("日志")
        self.resize(1040, 600)
        self._rows: list[dict] = []
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        bar = QHBoxLayout()
        self.cb_level = QComboBox()
        self.cb_level.addItem("全部级别", "")
        for level in LEVELS:
            self.cb_level.addItem(level, level)
        self.cb_source = QComboBox()
        self.cb_source.addItem("全部来源", "")
        sources = sorted({str(e.get("source") or "")
                          for e in self.events.recent(limit=self.MAX_ROWS)
                          if e.get("source")})
        for source in sources:
            self.cb_source.addItem(source, source)
        self.ed_query = QLineEdit()
        self.ed_query.setPlaceholderText("关键字（文案/工位/记录 id）")
        self.ck_tail = QCheckBox("实时 tail")
        self.ck_tail.setChecked(True)
        btn_refresh = QPushButton("刷新")
        btn_refresh.clicked.connect(self.refresh)
        btn_open = QPushButton("打开日志目录")
        btn_open.clicked.connect(
            lambda: QDesktopServices.openUrl(
                QUrl.fromLocalFile(str(self.events.root))))
        for widget in (self.cb_level, self.cb_source, self.ed_query, self.ck_tail,
                       btn_refresh, btn_open):
            bar.addWidget(widget)
        bar.addStretch(1)
        root.addLayout(bar)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["时间", "级别", "来源", "类型", "内容", "报警"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 170)
        self.table.setColumnWidth(1, 60)
        self.table.setColumnWidth(2, 76)
        self.table.setColumnWidth(3, 110)
        self.table.setColumnWidth(5, 48)
        self.table.itemSelectionChanged.connect(self._show_detail)
        root.addWidget(self.table, 1)

        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(105)
        self.detail.setPlaceholderText("选中一条事件查看完整字段")
        root.addWidget(self.detail)

        bottom = QHBoxLayout()
        self.lbl_status = QLabel("")
        self.lbl_status.setProperty("role", "dim")
        bottom.addWidget(self.lbl_status, 1)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.accept)
        bottom.addWidget(self.btn_close)
        root.addLayout(bottom)

        for widget in (self.cb_level, self.cb_source):
            widget.currentIndexChanged.connect(self.refresh)
        self.ed_query.textChanged.connect(self.refresh)
        self.events.added.connect(self._on_event)
        self.refresh()

    # ------------------------------------------------------------ 过滤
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
        self.lbl_status.setText(f"显示 {len(self._rows)} 条 / 最近 "
                                f"{self.events.history_days} 天")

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
        self.detail.setPlainText(
            "\n".join(f"{key}: {value}" for key, value in entry.items()))

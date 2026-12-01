"""报警中心：顶栏铃铛打开的确认抽屉。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHBoxLayout,
                               QHeaderView, QLabel, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from .. import theme
from ..services.alarms import alarm_key


class AlarmCenterDialog(QDialog):
    """列出最近 WARN/ERROR，支持逐条/全部确认。"""

    def __init__(self, entries: list[dict], acked: set[str],
                 on_ack=None, parent=None, on_logs=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("报警中心")
        self.resize(820, 440)
        self.entries = list(entries)
        self.acked = acked
        self.on_ack = on_ack
        self.on_logs = on_logs
        self.open_logs = False

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)
        self.summary = QLabel("")
        self.summary.setProperty("role", "dim")
        root.addWidget(self.summary)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["时间", "级别", "来源", "类型", "内容", "状态"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 155)
        self.table.setColumnWidth(1, 58)
        self.table.setColumnWidth(2, 72)
        self.table.setColumnWidth(3, 120)
        self.table.setColumnWidth(5, 70)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        root.addWidget(self.table, 1)

        row = QHBoxLayout()
        self.btn_ack = QPushButton("确认选中")
        self.btn_ack.setProperty("role", "primary")
        self.btn_ack.clicked.connect(self._ack_selected)
        self.btn_ack_all = QPushButton("全部确认")
        self.btn_ack_all.clicked.connect(self._ack_all)
        self.btn_logs = QPushButton("查看日志")
        self.btn_logs.clicked.connect(self._go_logs)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.reject)
        row.addWidget(self.btn_ack)
        row.addWidget(self.btn_ack_all)
        row.addWidget(self.btn_logs)
        row.addStretch(1)
        row.addWidget(self.btn_close)
        root.addLayout(row)
        self._fill()

    # ------------------------------------------------------------ 表格
    def _fill(self) -> None:
        self.table.setRowCount(0)
        for entry in self.entries:
            row = self.table.rowCount()
            self.table.insertRow(row)
            values = (
                str(entry.get("ts") or "").replace("T", " ")[:19],
                str(entry.get("level") or ""),
                str(entry.get("source") or ""),
                str(entry.get("kind") or "—"),
                str(entry.get("text") or ""),
                "已确认" if alarm_key(entry) in self.acked else "未确认",
            )
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, entry)
                item.setToolTip(text)
                if col == 1:
                    item.setForeground(QColor(
                        theme.BLOCK if text == "ERROR" else theme.WARN))
                elif col == 5:
                    item.setForeground(QColor(
                        theme.DIM if text == "已确认" else theme.WARN))
                elif alarm_key(entry) in self.acked:
                    item.setForeground(QColor(theme.DIM))
                self.table.setItem(row, col, item)
        self._update_buttons()
        self._update_summary()

    def _update_summary(self) -> None:
        total = len(self.entries)
        unread = sum(1 for e in self.entries if alarm_key(e) not in self.acked)
        self.summary.setText(f"最近 {total} 条报警 · 未确认 {unread} 条"
                             "（确认状态保存在 logs/alarm_ack.json）")

    def _update_buttons(self) -> None:
        has_sel = bool(self.table.selectionModel().selectedRows())
        self.btn_ack.setEnabled(has_sel)
        self.btn_ack_all.setEnabled(bool(self.entries))

    def _keys(self, rows=None) -> list[str]:
        out = []
        rows = rows or []
        for index in rows:
            item = self.table.item(index.row(), 0)
            entry = item.data(Qt.UserRole) if item is not None else None
            if entry:
                out.append(alarm_key(entry))
        return out

    def _ack(self, keys: list[str]) -> None:
        fresh = [key for key in keys if key and key not in self.acked]
        if not fresh:
            return
        self.acked.update(fresh)
        if callable(self.on_ack):
            try:
                self.on_ack(fresh)
            except Exception:
                pass
        self._fill()

    def _ack_selected(self) -> None:
        self._ack(self._keys(self.table.selectionModel().selectedRows()))

    def _ack_all(self) -> None:
        self._ack([alarm_key(e) for e in self.entries])

    def _go_logs(self) -> None:
        if callable(self.on_logs):
            # 精简模式：原地弹日志窗口，报警中心保持打开，关闭日志后还能继续确认
            self.on_logs()
            return
        self.open_logs = True
        self.accept()

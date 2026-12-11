"""人员 / 班次 / 人工确认原因主数据编辑。

主数据单独保存在 ``config/roster.json``；人工确认弹窗只显示启用项。
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout,
                               QHeaderView, QLabel, QMessageBox, QPushButton,
                               QTabWidget, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from scope.config.roster import (OperatorEntry, ReasonEntry, Roster,
                                 ShiftEntry, default_roster, validate_roster)


class _RosterPane(QWidget):
    def __init__(self, headers: tuple[str, str], rows, parent=None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(
            [headers[0], headers[1], "启用"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 150)
        self.table.setColumnWidth(2, 56)
        self.table.setMinimumHeight(200)
        root.addWidget(self.table, 1)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(8)
        add = QPushButton("添加一行")
        add.setProperty("role", "tool")
        add.clicked.connect(self.add_row)
        remove = QPushButton("删除选中")
        remove.setProperty("role", "tool")
        remove.clicked.connect(self.remove_rows)
        bar.addWidget(add)
        bar.addWidget(remove)
        bar.addStretch(1)
        root.addLayout(bar)

        for row in rows or ():
            self._append(*row)

    def _append(self, item_id: str, name: str, active: bool) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, value in enumerate((item_id, name)):
            cell = QTableWidgetItem(str(value or ""))
            if col == 0:
                cell.setToolTip("用于追溯 / MES 对接；留空则用名称")
            self.table.setItem(row, col, cell)
        check = QTableWidgetItem("")
        check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled
                       | Qt.ItemIsSelectable)
        check.setCheckState(Qt.Checked if active else Qt.Unchecked)
        check.setToolTip("停用的条目不进人工确认弹窗")
        self.table.setItem(row, 2, check)

    def add_row(self) -> None:
        self._append("", "", True)
        row = self.table.rowCount() - 1
        self.table.scrollToBottom()
        self.table.setCurrentCell(row, 1)
        self.table.editItem(self.table.item(row, 1))

    def remove_rows(self) -> None:
        rows = sorted({index.row() for index in
                       self.table.selectionModel().selectedRows()},
                      reverse=True)
        for row in rows:
            self.table.removeRow(row)

    def values(self) -> list[tuple[str, str, bool]]:
        out: list[tuple[str, str, bool]] = []
        for row in range(self.table.rowCount()):
            id_item = self.table.item(row, 0)
            name_item = self.table.item(row, 1)
            check = self.table.item(row, 2)
            item_id = (id_item.text().strip() if id_item else "")
            name = (name_item.text().strip() if name_item else "")
            active = bool(check and check.checkState() == Qt.Checked)
            if id_item is not None or name_item is not None:
                out.append((item_id, name, active))
        return out


class RosterDialog(QDialog):
    def __init__(self, roster: Roster | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("主数据 — 人员 / 班次 / 原因")
        self.setMinimumSize(700, 560)
        self._result = roster or default_roster()

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(10)
        note = QLabel(
            "主数据保存在 config/roster.json；人工确认弹窗只显示启用项。"
            "ID/代码用于追溯和 MES 对接，留空则用名称；改名不影响历史记录。")
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        root.addWidget(note)

        self.tabs = QTabWidget()
        self.pane_operators = _RosterPane(
            ("工号/ID", "姓名"),
            [(e.id, e.name, e.active) for e in self._result.operators])
        self.pane_shifts = _RosterPane(
            ("代码/ID", "名称"),
            [(e.id, e.name, e.active) for e in self._result.shifts])
        self.pane_reasons = _RosterPane(
            ("代码", "名称"),
            [(e.code, e.label, e.active) for e in self._result.manual_reasons])
        self.tabs.addTab(self.pane_operators, "操作员")
        self.tabs.addTab(self.pane_shifts, "班次")
        self.tabs.addTab(self.pane_reasons, "确认原因")
        root.addWidget(self.tabs, 1)

        self.btns = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok = self.btns.button(QDialogButtonBox.Ok)
        ok.setText("保存主数据")
        ok.setProperty("role", "primary")
        cancel = self.btns.button(QDialogButtonBox.Cancel)
        cancel.setText("取消")
        self.btns.accepted.connect(self._accept)
        self.btns.rejected.connect(self.reject)
        root.addWidget(self.btns)

    def _collect(self) -> Roster:
        operators = []
        for item_id, name, active in self.pane_operators.values():
            if not item_id and not name:
                continue
            operators.append(OperatorEntry(item_id or name, name, active))
        shifts = []
        for item_id, name, active in self.pane_shifts.values():
            if not item_id and not name:
                continue
            shifts.append(ShiftEntry(item_id or name, name, active))
        reasons = []
        for code, label, active in self.pane_reasons.values():
            if not code and not label:
                continue
            reasons.append(ReasonEntry(code or label, label, active))
        return Roster(operators=operators, shifts=shifts,
                      manual_reasons=reasons)

    def _accept(self) -> None:
        roster = self._collect()
        errors = validate_roster(roster)
        if errors:
            QMessageBox.warning(
                self, "主数据", "请先修正：\n\n" + "\n".join(errors[:8]))
            return
        self._result = roster
        super().accept()

    def roster(self) -> Roster:
        return self._result

"""人工确认完成：记录操作员、班次、原因；时间由检测线程记录。"""
from __future__ import annotations

from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFormLayout,
                               QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QVBoxLayout)

from .. import theme


class ManualConfirmDialog(QDialog):
    def __init__(self, step_name: str, operator: str = "",
                 shift: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("人工确认完成")
        self.setMinimumWidth(460)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        head = QLabel(f"工步：{step_name}")
        head.setStyleSheet("font-size:14px;font-weight:600;")
        head.setWordWrap(True)
        root.addWidget(head)
        note = QLabel("确认后该工步记为 OK，并在追溯记录里写入以下信息。")
        note.setProperty("role", "dim")
        note.setWordWrap(True)
        root.addWidget(note)

        form = QFormLayout()
        self.ed_operator = QLineEdit(operator)
        self.ed_operator.setPlaceholderText("操作员姓名/工号（必填）")
        self.ed_shift = QLineEdit(shift)
        self.ed_shift.setPlaceholderText("班次（可选，例如：白班/夜班）")
        self.ed_reason = QPlainTextEdit()
        self.ed_reason.setPlaceholderText(
            "确认原因（必填），例如：人工复核垫片已拆、相机遮挡导致未识别")
        self.ed_reason.setMinimumHeight(90)
        form.addRow("操作员", self.ed_operator)
        form.addRow("班次", self.ed_shift)
        form.addRow("原因", self.ed_reason)
        root.addLayout(form)

        self.btns = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.btns.button(QDialogButtonBox.Ok).setText("确认完成")
        self.btns.button(QDialogButtonBox.Ok).setProperty("role", "primary")
        self.btns.button(QDialogButtonBox.Cancel).setText("取消")
        self.btns.accepted.connect(self._accept)
        self.btns.rejected.connect(self.reject)
        root.addWidget(self.btns)

    def _accept(self) -> None:
        if not self.ed_operator.text().strip():
            QMessageBox.warning(self, "人工确认", "请填写操作员。")
            self.ed_operator.setFocus()
            return
        if not self.ed_reason.toPlainText().strip():
            QMessageBox.warning(self, "人工确认", "请填写确认原因。")
            self.ed_reason.setFocus()
            return
        super().accept()

    def values(self) -> tuple[str, str, str]:
        return (self.ed_operator.text().strip(),
                self.ed_reason.toPlainText().strip(),
                self.ed_shift.text().strip())

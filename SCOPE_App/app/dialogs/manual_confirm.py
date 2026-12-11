"""人工确认完成：单选卡片式点选，只有选“其他…”才展开输入框。

产线工位通常没有键盘，三个字段都必须能只靠点按完成；“其他…”只给少数
情况留文字入口。时间由检测线程记录。
"""
from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QDialog, QDialogButtonBox, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QSizePolicy,
                               QVBoxLayout, QWidget)

from scope.config.roster import OTHER_CODE, default_roster

from ..widgets.common import ElidedLabel

OTHER_LABEL = "其他…"
UNSPECIFIED = "未指定"


def _entries(items, label_key: str, value_key: str) -> list[dict]:
    """把 roster 字典 / 旧字符串名单统一成 [{label, value}]。"""
    if isinstance(items, str):
        items = re.split(r"[,，、;；\n\r]+", items)
    out: list[dict] = []
    seen: set[str] = set()
    for raw in items or ():
        if isinstance(raw, str):
            label, value = raw.strip(), raw.strip()
            active = True
        elif isinstance(raw, dict):
            label = str(raw.get(label_key) or raw.get("name") or
                        raw.get("label") or "").strip()
            value = str(raw.get(value_key) or raw.get("id") or
                        raw.get("code") or label).strip()
            active = raw.get("active", True) is not False
        else:
            continue
        if not label or not active or label == OTHER_LABEL:
            continue
        key = value or label
        if key.upper() == OTHER_CODE or key in seen:
            continue
        seen.add(key)
        out.append({"label": label, "value": key})
    return out


class _ChoiceRow(QWidget):
    """一组互斥单选卡片；选中“其他…”时在下面展开输入框。"""

    def __init__(self, title: str, options, selected: str = "",
                 other_placeholder: str = "", required: bool = True,
                 other_code: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("FieldRow")
        self._buttons: dict[str, QPushButton] = {}
        self._values: dict[str, str] = {}
        self._other_code = str(other_code or "")
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(9)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(8)
        label = QLabel(title)
        label.setObjectName("FieldLabel")
        badge = QLabel("必填" if required else "可选")
        badge.setObjectName("FieldBadge")
        badge.setProperty("required", bool(required))
        head.addWidget(label)
        head.addStretch(1)
        head.addWidget(badge)
        root.addLayout(head)

        grid_host = QWidget()
        grid_host.setObjectName("OptionGrid")
        grid = QGridLayout(grid_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(9)
        grid.setVerticalSpacing(9)

        self.other_button = self._make_option(OTHER_LABEL, "", other=True)
        self.other_button.toggled.connect(self._on_other_toggled)
        buttons = [self._make_option(item["label"], item["value"])
                   for item in options]
        for index, btn in enumerate(buttons):
            grid.addWidget(btn, index // 2, index % 2)
        row, col = divmod(len(buttons), 2)
        if col == 0:
            grid.addWidget(self.other_button, row, 0, 1, 2)
        else:
            grid.addWidget(self.other_button, row, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        root.addWidget(grid_host)

        self.editor = QLineEdit()
        self.editor.setMinimumHeight(42)
        self.editor.setMaxLength(200)
        self.editor.setPlaceholderText(other_placeholder)
        self.editor.hide()
        root.addWidget(self.editor)

        if selected:
            for label, value in self._values.items():
                if selected in (label, value):
                    self._buttons[label].setChecked(True)
                    break

    def _make_option(self, text: str, value: str,
                     other: bool = False) -> QPushButton:
        btn = QPushButton()
        btn.setObjectName("OptionCard")
        btn.setCheckable(True)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setMinimumHeight(52)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        btn.setAccessibleName(text)
        if other:
            btn.setProperty("other", True)
        lay = QHBoxLayout(btn)
        lay.setContentsMargins(14, 0, 14, 0)
        lay.setSpacing(11)

        radio = QLabel()
        radio.setObjectName("OptionRadio")
        radio.setFixedSize(18, 18)
        if other:
            radio.setProperty("other", True)
        dot = QLabel()
        dot.setObjectName("OptionDot")
        dot.setFixedSize(6, 6)
        rlay = QVBoxLayout(radio)
        rlay.setContentsMargins(0, 0, 0, 0)
        rlay.addWidget(dot, 0, Qt.AlignCenter)

        label = ElidedLabel(text)
        label.setObjectName("OptionText")
        check = QLabel("✓")
        check.setObjectName("OptionCheck")
        check.setFixedSize(20, 20)
        check.setAlignment(Qt.AlignCenter)

        lay.addWidget(radio, 0, Qt.AlignVCenter)
        lay.addWidget(label, 1)
        lay.addWidget(check, 0, Qt.AlignVCenter)
        # 子控件不接收鼠标，点文字/圆点/对勾都算点整张卡。
        for child in (radio, dot, label, check):
            child.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        btn._radio = radio
        btn._dot = dot
        btn._text = label
        btn._check = check
        btn.toggled.connect(
            lambda checked, b=btn: self._sync_option(b, checked))
        self._group.addButton(btn)
        self._buttons[text] = btn
        self._values[text] = value
        return btn

    @staticmethod
    def _sync_option(btn: QPushButton, checked: bool) -> None:
        """QSS 不支持跨父级的选中态，子控件用动态属性手动同步。"""
        for child in (btn._radio, btn._dot, btn._text, btn._check):
            child.setProperty("selected", bool(checked))
            child.style().unpolish(child)
            child.style().polish(child)

    def _on_other_toggled(self, checked: bool) -> None:
        self.editor.setVisible(checked)
        if checked:
            self.editor.setFocus()
        win = self.window()
        if win is not None and win.isVisible():
            win.adjustSize()

    def is_other(self) -> bool:
        return self.other_button.isChecked()

    def value(self) -> str:
        if self.is_other():
            return self.editor.text().strip()
        for text, btn in self._buttons.items():
            if btn.isChecked():
                return text
        return ""

    def code(self) -> str:
        """选中项的稳定 ID/代码；「其他…」返回固定 OTHER 代码。"""
        if self.is_other():
            return self._other_code
        for text, btn in self._buttons.items():
            if btn.isChecked():
                return self._values.get(text, text)
        return ""

    def select(self, text: str) -> bool:
        """按选项文字或 ID/代码选中；测试和外部预填用。"""
        for label, value in self._values.items():
            if str(text) in (label, value):
                self._buttons[label].setChecked(True)
                return True
        return False

    def focus_choice(self) -> None:
        if self.is_other():
            self.editor.setFocus()
            return
        for btn in self._buttons.values():
            if btn.isChecked():
                btn.setFocus()
                return
        if self._buttons:
            next(iter(self._buttons.values())).setFocus()
        else:
            self.other_button.setFocus()


class ManualConfirmDialog(QDialog):
    def __init__(self, step_name: str, operator: str = "",
                 shift: str = "", parent=None, *, operators=(),
                 shifts=(), reasons=()) -> None:
        super().__init__(parent)
        self.setObjectName("ManualConfirm")
        self.setWindowTitle("人工确认完成")
        self.setMinimumWidth(640)
        root = QVBoxLayout(self)
        root.setContentsMargins(26, 26, 26, 18)
        root.setSpacing(12)

        header = QWidget()
        header.setObjectName("DialogHeader")
        hbox = QVBoxLayout(header)
        hbox.setContentsMargins(0, 0, 0, 0)
        hbox.setSpacing(0)
        status = QLabel("●  待人工确认")
        status.setObjectName("StatusPill")
        status_row = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 0)
        status_row.addWidget(status)
        status_row.addStretch(1)
        hbox.addLayout(status_row)
        hbox.addSpacing(12)
        head = QLabel(step_name)
        head.setObjectName("DialogTitle")
        head.setWordWrap(True)
        hbox.addWidget(head)
        hbox.addSpacing(7)
        meta = QLabel("确认后记为 OK  ·  写入追溯记录")
        meta.setObjectName("DialogMeta")
        hbox.addWidget(meta)
        root.addWidget(header)
        root.addWidget(self._divider())

        defaults = default_roster()
        operator_options = _entries(operators, "name", "id")
        if operator and not any(operator in (e["label"], e["value"])
                                for e in operator_options):
            operator_options.insert(0, {"label": operator, "value": operator})
        if not operator_options:
            operator_options = [{"label": UNSPECIFIED, "value": ""}]

        shift_options = _entries(shifts, "name", "id")
        if not shift_options:
            shift_options = [{"label": e.name, "value": e.id}
                             for e in defaults.shifts]
        if shift and not any(shift in (e["label"], e["value"])
                             for e in shift_options):
            shift_options.insert(0, {"label": shift, "value": shift})

        reason_options = _entries(reasons, "label", "code")
        if not reason_options:
            reason_options = [{"label": e.label, "value": e.code}
                              for e in defaults.manual_reasons]

        self.row_operator = _ChoiceRow(
            "操作员", operator_options, selected=operator, required=True,
            other_placeholder="请输入操作员姓名/工号")
        self.row_shift = _ChoiceRow(
            "班次", shift_options, selected=shift, required=False,
            other_placeholder="请输入班次，例如：中班/支援班")
        self.row_reason = _ChoiceRow(
            "确认原因", reason_options, required=True, other_code=OTHER_CODE,
            other_placeholder="请填写确认原因，例如：人工复核垫片已拆、"
                              "相机遮挡导致未识别")
        root.addWidget(self.row_operator)
        root.addWidget(self._divider())
        root.addWidget(self.row_shift)
        root.addWidget(self._divider())
        root.addWidget(self.row_reason)
        root.addStretch(1)
        root.addWidget(self._divider())

        footer = QWidget()
        footer.setObjectName("DialogFooter")
        fbox = QHBoxLayout(footer)
        fbox.setContentsMargins(0, 0, 0, 0)
        fbox.setSpacing(12)
        hint = QLabel("选中整卡高亮；「其他…」才展开输入")
        hint.setObjectName("FootHint")
        fbox.addWidget(hint)
        fbox.addStretch(1)

        self.btns = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok = self.btns.button(QDialogButtonBox.Ok)
        ok.setObjectName("DialogOk")
        ok.setText("确认完成")
        ok.setProperty("role", "primary")
        ok.setCursor(Qt.PointingHandCursor)
        ok.setMinimumHeight(42)
        ok.setMinimumWidth(148)
        ok.setDefault(True)
        cancel = self.btns.button(QDialogButtonBox.Cancel)
        cancel.setObjectName("DialogCancel")
        cancel.setText("取消")
        cancel.setCursor(Qt.PointingHandCursor)
        cancel.setMinimumHeight(42)
        cancel.setMinimumWidth(100)
        self.btns.accepted.connect(self._accept)
        self.btns.rejected.connect(self.reject)
        fbox.addWidget(self.btns)
        root.addWidget(footer)

    @staticmethod
    def _divider() -> QFrame:
        line = QFrame()
        line.setObjectName("HLine")
        line.setFixedHeight(1)
        return line

    def _accept(self) -> None:
        if not self.row_operator.value():
            text = ("已选「其他…」，请填写操作员。"
                    if self.row_operator.is_other() else "请选择操作员。")
            QMessageBox.warning(self, "人工确认", text)
            self.row_operator.focus_choice()
            return
        if not self.row_reason.value():
            text = ("已选「其他…」，请填写确认原因。"
                    if self.row_reason.is_other() else "请选择确认原因。")
            QMessageBox.warning(self, "人工确认", text)
            self.row_reason.focus_choice()
            return
        super().accept()

    def values(self) -> tuple[str, str, str]:
        return (self.row_operator.value(),
                self.row_reason.value(),
                self.row_shift.value())

    def selection(self) -> dict:
        """显示名 + 稳定 ID/代码，供记录和 MES 对接使用。"""
        return {
            "operator": self.row_operator.value(),
            "operator_id": self.row_operator.code(),
            "shift": self.row_shift.value(),
            "shift_id": self.row_shift.code(),
            "reason": self.row_reason.value(),
            "reason_code": self.row_reason.code(),
        }

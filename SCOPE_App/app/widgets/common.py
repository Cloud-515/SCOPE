"""界面通用小部件：卡片、状态徽标、数值行、图像转换。"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QProgressBar,
                               QPushButton, QSizePolicy, QToolButton,
                               QVBoxLayout, QWidget)

from .. import theme


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    """OpenCV 的 BGR ndarray -> QImage（深拷贝，避免缓冲区被回收）。"""
    if bgr is None:
        return QImage()
    if bgr.ndim == 2:
        h, w = bgr.shape
        return QImage(bgr.data, w, h, bgr.strides[0], QImage.Format_Grayscale8).copy()
    arr = np.ascontiguousarray(bgr)
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, arr.strides[0], QImage.Format_BGR888).copy()


class Card(QFrame):
    """带标题的卡片容器（对应方案里的 Card 视觉）。"""

    def __init__(self, title: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        if title:
            head = QFrame()
            head.setObjectName("CardHead")
            h = QHBoxLayout(head)
            h.setContentsMargins(0, 0, 8, 0)
            h.setSpacing(4)
            self.title_label = QLabel(title)
            self.title_label.setObjectName("CardTitle")
            self.sub_label = QLabel("")
            self.sub_label.setProperty("role", "dim")
            h.addWidget(self.title_label)
            h.addStretch(1)
            h.addWidget(self.sub_label)
            outer.addWidget(head)
            self.head = head
            self.head_layout = h
        else:
            self.title_label = None
            self.sub_label = None
            self.head = None
            self.head_layout = None
        holder = QWidget()
        self.body = QVBoxLayout(holder)
        self.body.setContentsMargins(10, 8, 10, 10)
        self.body.setSpacing(6)
        outer.addWidget(holder)
        self.body_widget = holder
        self._collapsed = False

    def set_sub(self, text: str) -> None:
        if self.sub_label is not None:
            text = str(text)
            self.sub_label.setToolTip(text)
            if self.sub_label.text() != text:
                self.sub_label.setText(text)

    def set_collapsed(self, collapsed: bool) -> None:
        """折叠时只保留标题行；分区顺序/数据更新不受影响。"""
        self._collapsed = bool(collapsed)
        self.body_widget.setVisible(not self._collapsed)

    def is_collapsed(self) -> bool:
        return self._collapsed

    def add_collapse_button(self, expanded: bool = True) -> QToolButton:
        """标题栏加展开/收起箭头；返回按钮方便外部联动。"""
        if self.head_layout is None:
            return None
        chevron = QToolButton()
        chevron.setAutoRaise(True)
        chevron.setFixedSize(20, 20)
        chevron.setCheckable(True)
        chevron.setChecked(bool(expanded))
        chevron.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        chevron.setToolTip("展开 / 收起")
        def _toggle(checked: bool) -> None:
            self.set_collapsed(not checked)
            chevron.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        chevron.toggled.connect(_toggle)
        self.head_layout.insertWidget(0, chevron)
        self.set_collapsed(not expanded)
        return chevron


class HintBanner(QFrame):
    """浅底提示条：标题 + 一行/两行说明，用于页面内的规则提示。"""

    def __init__(self, title: str, text: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("HintBanner")
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(2)
        self.title_label = QLabel(title)
        self.title_label.setProperty("role", "bodyStrong")
        self.text_label = QLabel(text)
        self.text_label.setProperty("role", "caption")
        self.text_label.setWordWrap(True)
        v.addWidget(self.title_label)
        v.addWidget(self.text_label)


class Badge(QLabel):
    """状态徽标：wait / ing / ok / ng / warn / skip。"""

    def __init__(self, text: str = "", role: str = "wait", parent=None) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumWidth(40)
        self.set_status(text, role)

    def set_status(self, text: str, role: str) -> None:
        self.setText(text)
        self.setStyleSheet(theme.badge_qss(role))


class StatRow(QWidget):
    """一行“标签 + 数值”。"""

    def __init__(self, label: str, value: str = "", mono: bool = True, parent=None) -> None:
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        self.label = QLabel(label)
        self.label.setProperty("role", "dim")
        self.value = QLabel(value)
        self.value.setProperty("role", "mono" if mono else "value")
        self.value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._last_text: str | None = None
        self._last_color: str | None = None
        h.addWidget(self.label)
        h.addStretch(1)
        h.addWidget(self.value)

    def set_value(self, text: str, color: str | None = None) -> None:
        text = str(text)
        if text != self._last_text:
            self._last_text = text
            self.value.setText(text)
        if color != self._last_color:
            self._last_color = color
            self.value.setStyleSheet(f"color:{color};" if color else "")


class MetricStrip(QWidget):
    """一行指标块：中文标签在上，数值用 mono，单位用 caption。

    用于“记录 62 · 录像 60 · 占用 0.33 GB”这类中英混排数据，
    避免整句套等宽字体导致中文字形回退。
    """

    def __init__(self, count: int = 5, parent=None) -> None:
        super().__init__(parent)
        self._items: list[tuple[QLabel, QLabel, QLabel]] = []
        box = QHBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(18)
        for index in range(max(1, count)):
            if index:
                line = QFrame()
                line.setObjectName("MetricSep")
                line.setFixedWidth(1)
                line.setMinimumHeight(34)
                box.addWidget(line)
            cell = QWidget()
            cell.setObjectName("SettingsRow")
            v = QVBoxLayout(cell)
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(3)
            label = QLabel("")
            label.setProperty("role", "metricLabel")
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(3)
            value = QLabel("—")
            value.setProperty("role", "metricValue")
            unit = QLabel("")
            unit.setProperty("role", "metricUnit")
            row.addWidget(value, 0, Qt.AlignBottom)
            row.addWidget(unit, 0, Qt.AlignBottom)
            row.addStretch(1)
            v.addWidget(label)
            v.addLayout(row)
            box.addWidget(cell, 1)
            self._items.append((label, value, unit))

    def set_metrics(self, metrics) -> None:
        for index, (label, value, unit) in enumerate(metrics):
            if index >= len(self._items):
                break
            lbl, val, uni = self._items[index]
            lbl.setText(str(label))
            val.setText(str(value))
            uni.setText(str(unit))


class BarRow(QWidget):
    """一行“标签 + 进度条 + 数值”（用于各环节耗时占比）。"""

    def __init__(self, label: str, maximum: float = 100.0, parent=None) -> None:
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        self.label = QLabel(label)
        self.label.setProperty("role", "dim")
        self.label.setFixedWidth(64)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.bar.setFixedHeight(6)
        self.value = QLabel("—")
        self.value.setProperty("role", "mono")
        self.value.setFixedWidth(58)
        self.value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._last_num: float | None = None
        self._last_text: str | None = None
        self._last_color: str | None = None
        h.addWidget(self.label)
        h.addWidget(self.bar, 1)
        h.addWidget(self.value)
        self._max = max(1.0, maximum)

    def set_value(self, value: float, text: str | None = None,
                  color: str | None = None) -> None:
        value = float(value)
        if value != self._last_num:
            self._last_num = value
            self.bar.setValue(int(max(0.0, min(100.0, value / self._max * 100.0))))
        shown = text if text is not None else f"{value:.0f}"
        if shown != self._last_text:
            self._last_text = shown
            self.value.setText(shown)
        if color != self._last_color:
            self._last_color = color
            self.bar.setStyleSheet(
                f"QProgressBar::chunk{{background:{color or theme.ACCENT};border-radius:2px;}}")


def hline() -> QFrame:
    line = QFrame()
    line.setObjectName("HLine")
    line.setFixedHeight(1)
    return line


def mono_label(text: str = "", size: int = 12, color: str = theme.TEXT) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(f"font-family:{theme.MONO}; font-size:{size}px; color:{color};"
                        "background:transparent;")
    return label


class ElidedLabel(QLabel):
    """单行省略标签：保留全文到 tooltip，宽度不够时右侧显示省略号。

    状态条的消息经常是长路径/长错误，直接 setText 会把右侧时钟挤出屏幕。
    """

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__("", parent)
        self._full_text = ""
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:                  # noqa: N802
        self._full_text = str(text)
        self.setToolTip(self._full_text)
        self._apply_elide()

    def full_text(self) -> str:
        return self._full_text

    def resizeEvent(self, event) -> None:                  # noqa: N802
        super().resizeEvent(event)
        self._apply_elide()

    def _apply_elide(self) -> None:
        width = max(0, self.width() - 4)
        if width <= 0 or not self._full_text:
            if self.text() != self._full_text:
                super().setText(self._full_text)
            return
        elided = self.fontMetrics().elidedText(
            self._full_text, Qt.ElideRight, width)
        if self.text() != elided:
            super().setText(elided)


class StepConfirmButton(QPushButton):
    """人工确认按钮：把「工步N」做成更大、琥珀色的重点。

    QPushButton 不支持富文本，所以按钮内放一个透明 QLabel；标签不接收鼠标，
    点击仍然由按钮处理。
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._seq = 0
        self.setText("")
        self._label = QLabel("", self)
        self._label.setTextFormat(Qt.RichText)
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._label.setStyleSheet("background:transparent;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._label)
        self.setMinimumHeight(40)
        self._refresh()

    def set_step(self, seq: int | None) -> None:
        self._seq = int(seq or 0)
        self._refresh()

    def setEnabled(self, enabled: bool) -> None:           # noqa: N802
        super().setEnabled(enabled)
        if hasattr(self, "_label"):
            self._refresh()

    def _refresh(self) -> None:
        enabled = self.isEnabled()
        pre = "#FFFFFF" if enabled else theme.DISABLED_FG
        step = "#FFE08A" if enabled else theme.DISABLED_FG
        if self._seq:
            self._label.setText(
                f'<span style="color:{pre};'
                f'font-size:{theme.TYPE["touchBody"]}px;">人工确认完成</span> '
                f'<span style="color:{step};'
                f'font-size:{theme.TYPE["clock"]}px;font-weight:600;">'
                f'工步{self._seq}</span>')
            self.setAccessibleName(f"人工确认完成工步{self._seq}")
            self.setToolTip(f"人工确认完成工步{self._seq}")
        else:
            self._label.setText(
                f'<span style="color:{pre};'
                f'font-size:{theme.TYPE["touchBody"]}px;">人工确认完成…</span>')
            self.setAccessibleName("人工确认完成")
            self.setToolTip("先选择一个未完成工步")

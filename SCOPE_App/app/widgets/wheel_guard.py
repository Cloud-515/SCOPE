"""全局滚轮保护：下拉框 / 数字框 / 日期框不吃滚轮。

配置页的表单大多在 ``QScrollArea`` 里，鼠标滚轮滚页面时如果指针正好
停在 QComboBox / QSpinBox / QDateEdit 上，Qt 会顺手改掉选项或数值。
这里用应用级事件过滤器统一拦截：滚轮改成滚动外层页面，绝不改值；
下拉列表、日期日历等弹窗是独立窗口，滚轮仍由它们自己处理。
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import (QAbstractScrollArea, QAbstractSpinBox,
                               QApplication, QComboBox, QWidget)

_GUARD: "WheelGuard | None" = None


class WheelGuard(QObject):
    """把配置控件上的滚轮转发给外层滚动区，而不是改值。"""

    def eventFilter(self, obj, event) -> bool:             # noqa: N802
        if event.type() != QEvent.Wheel or not isinstance(obj, QWidget):
            return False
        target = self._config_widget(obj)
        if target is None:
            return False
        # 下拉列表 / QDateEdit 日历是独立弹窗，滚轮继续由弹窗自己处理
        if obj.window() is not target.window():
            return False
        area = self._scroll_area(target)
        if area is not None:
            self._scroll(area, event)
        return True

    @staticmethod
    def _config_widget(obj: QWidget) -> QWidget | None:
        widget = obj
        while widget is not None:
            if isinstance(widget, (QComboBox, QAbstractSpinBox)):
                return widget
            widget = widget.parentWidget()
        return None

    @staticmethod
    def _scroll_area(widget: QWidget) -> QAbstractScrollArea | None:
        parent = widget.parentWidget()
        while parent is not None:
            if isinstance(parent, QAbstractScrollArea):
                return parent
            parent = parent.parentWidget()
        return None

    @staticmethod
    def _scroll(area: QAbstractScrollArea, event) -> None:
        """按滚轮增量滚动外层页面；一档约 3 行，和常见滚动区一致。"""
        pixel = event.pixelDelta()
        angle = event.angleDelta()
        vbar = area.verticalScrollBar()
        if pixel.y():
            vbar.setValue(vbar.value() - pixel.y())
        elif angle.y():
            vbar.setValue(vbar.value() - int(
                angle.y() / 120.0 * vbar.singleStep() * 3))
        hbar = area.horizontalScrollBar()
        if pixel.x():
            hbar.setValue(hbar.value() - pixel.x())
        elif angle.x():
            hbar.setValue(hbar.value() - int(
                angle.x() / 120.0 * hbar.singleStep() * 3))


def install_wheel_guard(app: QApplication | None = None) -> WheelGuard | None:
    """幂等安装；返回 guard 以保持强引用。"""
    global _GUARD
    app = app or QApplication.instance()
    if app is None:
        return None
    if _GUARD is not None and _GUARD.parent() is app:
        return _GUARD
    _GUARD = WheelGuard(app)
    app.installEventFilter(_GUARD)
    return _GUARD

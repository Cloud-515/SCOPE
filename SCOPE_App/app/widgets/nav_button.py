"""左侧导航按钮：统一尺寸的矢量线性图标 + 文字。

原先用 Unicode 字形（◉ ☰ ⊞ …）当图标，会落到不同字体上：
有的来自中文字体、有的来自 Segoe UI Emoji，字号、粗细、基线都对不齐。
这里在统一的 20×20 画布上用 QPainter 画线稿，线宽 1.5、圆头圆角，
选中/悬停只换颜色，保证 8 个图标视觉重量一致。
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (QColor, QGuiApplication, QIcon, QPainter,
                           QPainterPath, QPen, QPixmap)
from PySide6.QtWidgets import QToolButton

from .. import theme

VIEW = 20.0          # 设计画布边长（逻辑单位）
STROKE = 1.5         # 线宽，随画布等比缩放
ICON_SIZE = 20       # 显示尺寸（px）

_CACHE: dict[tuple[str, str, float], QPixmap] = {}


def _dot(p: QPainter, x: float, y: float, r: float) -> None:
    p.setBrush(QColor(p.pen().color()))
    p.drawEllipse(QPointF(x, y), r, r)
    p.setBrush(Qt.NoBrush)


# ---------------------------------------------------------------- 图标线稿
def _live(p: QPainter) -> None:
    """监控：显示器 + 中心录制点。"""
    p.drawRoundedRect(QRectF(2.75, 4.25, 14.5, 10.5), 1.6, 1.6)
    _dot(p, 10, 9.5, 1.55)
    p.drawLine(QPointF(10, 14.75), QPointF(10, 17.4))
    p.drawLine(QPointF(7.2, 17.4), QPointF(12.8, 17.4))


def _recipe(p: QPainter) -> None:
    """配方：带夹板的工序卡。"""
    p.drawRoundedRect(QRectF(4.3, 3.9, 11.4, 13.3), 1.5, 1.5)
    p.drawRoundedRect(QRectF(7.4, 2.5, 5.2, 2.8), 0.9, 0.9)
    for y in (8.9, 11.9):
        p.drawLine(QPointF(7.3, y), QPointF(12.7, y))
    p.drawLine(QPointF(7.3, 14.9), QPointF(10.8, 14.9))


def _calib(p: QPainter) -> None:
    """配置台：三条滑杆。"""
    for y, x in ((5.6, 12.4), (10.0, 7.2), (14.4, 13.2)):
        p.drawLine(QPointF(3.0, y), QPointF(17.0, y))
        _dot(p, x, y, 1.55)


def _station(p: QPainter) -> None:
    """工位：定位针。"""
    path = QPainterPath(QPointF(10, 17.4))
    path.cubicTo(QPointF(8.9, 16.2), QPointF(4.7, 12.2), QPointF(4.7, 8.5))
    path.arcTo(QRectF(4.7, 3.2, 10.6, 10.6), 180, -180)
    path.cubicTo(QPointF(15.3, 12.2), QPointF(11.1, 16.2),
                 QPointF(10, 17.4))
    p.drawPath(path)
    p.drawEllipse(QPointF(10, 8.5), 2.15, 2.15)


def _records(p: QPainter) -> None:
    """追溯：记录表。"""
    p.drawRoundedRect(QRectF(3.2, 4.2, 13.6, 11.6), 1.5, 1.5)
    p.drawLine(QPointF(3.2, 8.0), QPointF(16.8, 8.0))
    p.drawLine(QPointF(8.0, 8.0), QPointF(8.0, 15.8))


def _diag(p: QPainter) -> None:
    """诊断：心跳波形。"""
    path = QPainterPath(QPointF(2.8, 10.8))
    for x, y in ((6.1, 10.8), (8.0, 6.3), (11.3, 14.8),
                 (13.2, 10.8), (17.2, 10.8)):
        path.lineTo(QPointF(x, y))
    p.drawPath(path)


def _settings(p: QPainter) -> None:
    """设置：齿轮（圆盘 + 8 个短齿 + 轴心）。"""
    p.drawEllipse(QPointF(10, 10), 5.6, 5.6)
    p.drawEllipse(QPointF(10, 10), 2.0, 2.0)
    for i in range(8):
        a = math.radians(i * 45 + 22.5)
        ca, sa = math.cos(a), math.sin(a)
        p.drawLine(QPointF(10 + ca * 5.7, 10 + sa * 5.7),
                   QPointF(10 + ca * 6.9, 10 + sa * 6.9))


def _logs(p: QPainter) -> None:
    """日志：终端窗口。"""
    p.drawRoundedRect(QRectF(3.0, 4.4, 14.0, 11.4), 1.5, 1.5)
    path = QPainterPath(QPointF(6.4, 8.2))
    path.lineTo(QPointF(8.6, 10.3))
    path.lineTo(QPointF(6.4, 12.4))
    p.drawPath(path)
    p.drawLine(QPointF(10.2, 12.4), QPointF(13.6, 12.4))


_GLYPHS = {
    "live": _live,
    "recipe": _recipe,
    "calib": _calib,
    "station": _station,
    "records": _records,
    "diag": _diag,
    "settings": _settings,
    "logs": _logs,
}


def _ratio() -> float:
    app = QGuiApplication.instance()
    screen = app.primaryScreen() if app is not None else None
    return float(screen.devicePixelRatio()) if screen is not None else 1.0


def _render(key: str, color: str, ratio: float) -> QPixmap:
    cached = _CACHE.get((key, color, ratio))
    if cached is not None:
        return cached
    side = max(1, int(round(VIEW * ratio)))
    pm = QPixmap(side, side)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.scale(ratio, ratio)
    pen = QPen(QColor(color), STROKE)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    _GLYPHS[key](p)
    p.end()
    pm.setDevicePixelRatio(ratio)
    _CACHE[(key, color, ratio)] = pm
    return pm


def nav_icon(key: str, color: str) -> QIcon:
    """按当前屏幕 DPR 生成图标；同一 (key, color) 复用位图。"""
    icon = QIcon()
    for ratio in {1.0, _ratio(), 2.0, 3.0}:
        icon.addPixmap(_render(key, color, ratio))
    return icon


class NavButton(QToolButton):
    """图标在文字上方；选中用强调色，悬停用正文色。"""

    def __init__(self, key: str, label: str, parent=None) -> None:
        super().__init__(parent)
        self.key = key
        self.setText(label)
        self.setObjectName("NavBtn")
        self.setCheckable(True)
        self.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
        self._hover = False
        self._sync_icon()
        self.toggled.connect(lambda _checked: self._sync_icon())

    def _sync_icon(self) -> None:
        if self.isChecked():
            color = theme.ACCENT
        elif self._hover:
            color = theme.TEXT
        else:
            color = theme.DIM
        self.setIcon(nav_icon(self.key, color))

    def enterEvent(self, event):  # noqa: N802 - Qt 命名
        self._hover = True
        self._sync_icon()
        super().enterEvent(event)

    def leaveEvent(self, event):  # noqa: N802 - Qt 命名
        self._hover = False
        self._sync_icon()
        super().leaveEvent(event)

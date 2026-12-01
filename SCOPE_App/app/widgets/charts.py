"""轻量图表：不引入 matplotlib，全部 QPainter 绘制。

用于追溯页的工步甘特/信号曲线和统计条形图，以及诊断页的信号浏览器。
颜色沿用 theme 的语义色，保证和监控画面一致。
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import theme


def _fmt(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


class LineChart(QWidget):
    """多序列折线图，支持阈值线、滚轮缩放、拖动平移、双击复位。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._series: list[dict] = []
        self._thresholds: list[dict] = []
        self._x_label = ""
        self._y_label = ""
        self._normalize = False
        self._zoom = 1.0
        self._center = 0.5
        self._drag = None
        self.setMouseTracking(True)
        self.setToolTip("滚轮缩放 · 左键拖动平移 · 双击复位")

    def set_series(self, series: list[dict], thresholds: list[dict] | None = None,
                   x_label: str = "", y_label: str = "",
                   normalize: bool = False) -> None:
        self._series = [dict(s) for s in (series or [])]
        self._thresholds = [dict(t) for t in (thresholds or [])]
        self._x_label = x_label
        self._y_label = y_label
        self._normalize = bool(normalize)
        self._zoom = 1.0
        self._center = 0.5
        self.update()

    def clear(self) -> None:
        self.set_series([])

    # ------------------------------------------------------------ 数据范围
    def _bounds(self):
        xs: list[float] = []
        ys: list[float] = []
        for series in self._series:
            for x, y in series.get("points") or []:
                if y is None:
                    continue
                xs.append(float(x))
                ys.append(float(y))
        if not xs:
            return 0.0, 1.0, 0.0, 1.0
        xmin, xmax = min(xs), max(xs)
        if xmax <= xmin:
            xmax = xmin + 1.0
        if self._normalize:
            return xmin, xmax, 0.0, 1.0
        ymin, ymax = min(ys), max(ys)
        if ymax <= ymin:
            ymax = ymin + 1.0
        pad = (ymax - ymin) * 0.08
        return xmin, xmax, ymin - pad, ymax + pad

    def _visible_x(self, xmin: float, xmax: float):
        width = (xmax - xmin) / max(1e-6, self._zoom)
        center = xmin + (xmax - xmin) * max(0.0, min(1.0, self._center))
        left = max(xmin, min(xmax - width, center - width / 2))
        return left, left + width

    def _series_points(self, series: dict, ymin: float, ymax: float):
        points = series.get("points") or []
        if not self._normalize:
            return [(float(x), float(y)) for x, y in points if y is not None]
        vals = [float(y) for _x, y in points if y is not None]
        if not vals:
            return []
        lo, hi = min(vals), max(vals)
        span = hi - lo or 1.0
        return [(float(x), (float(y) - lo) / span) for x, y in points if y is not None]

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, event) -> None:                     # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(theme.PANEL))
        rect = QRectF(6, 6, max(10, self.width() - 12), max(10, self.height() - 12))
        left, top = rect.left() + 48, rect.top() + 22
        right, bottom = rect.right() - 12, rect.bottom() - 28
        plot = QRectF(left, top, max(20, right - left), max(20, bottom - top))
        if not self._series:
            painter.setPen(QColor(theme.DIM))
            painter.drawText(plot, Qt.AlignCenter, "暂无可绘制的信号")
            return
        xmin, xmax, ymin, ymax = self._bounds()
        vx0, vx1 = self._visible_x(xmin, xmax)

        # 网格 + 轴标签
        grid_pen = QPen(QColor(theme.LINE), 1)
        painter.setPen(grid_pen)
        for i in range(5):
            y = plot.top() + plot.height() * i / 4.0
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        for i in range(4):
            x = plot.left() + plot.width() * i / 3.0
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
        painter.setPen(QColor(theme.DIM))
        font = QFont("Consolas", 8)
        painter.setFont(font)
        for i in range(5):
            value = ymax - (ymax - ymin) * i / 4.0
            if self._normalize:
                value = 1.0 - i / 4.0
            y = plot.top() + plot.height() * i / 4.0
            painter.drawText(QRectF(0, y - 8, left - 6, 16),
                             Qt.AlignRight | Qt.AlignVCenter, _fmt(value))
        for i in range(4):
            value = vx0 + (vx1 - vx0) * i / 3.0
            x = plot.left() + plot.width() * i / 3.0
            painter.drawText(QRectF(x - 28, bottom + 4, 56, 16),
                             Qt.AlignCenter, _fmt(value))
        if self._x_label:
            painter.drawText(QRectF(plot.left(), bottom + 15, plot.width(), 16),
                             Qt.AlignCenter, self._x_label)
        if self._y_label:
            painter.save()
            painter.translate(4, plot.center().y())
            painter.rotate(-90)
            painter.drawText(QRectF(-plot.height() / 2, -10, plot.height(), 16),
                             Qt.AlignCenter, self._y_label)
            painter.restore()

        def to_px(x: float, y: float) -> QPointF:
            px = plot.left() + (x - vx0) / max(1e-9, vx1 - vx0) * plot.width()
            py = plot.bottom() - (y - ymin) / max(1e-9, ymax - ymin) * plot.height()
            return QPointF(px, py)

        # 阈值线
        for th in self._thresholds:
            value = float(th.get("value", 0.0))
            if not (ymin <= value <= ymax):
                continue
            y = to_px(vx0, value).y()
            pen = QPen(QColor(th.get("color") or theme.WARN), 1, Qt.DashLine)
            painter.setPen(pen)
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            label = str(th.get("label") or _fmt(value))
            painter.setPen(QColor(th.get("color") or theme.WARN))
            painter.drawText(QPointF(plot.left() + 4, y - 3), label)

        # 序列
        legend = []
        painter.setClipRect(plot)
        for series in self._series:
            points = self._series_points(series, ymin, ymax)
            points = [(x, y) for x, y in points if vx0 <= x <= vx1]
            if len(points) < 2:
                # 单点也画出来，避免“只有一帧”时看着像空图
                if len(points) == 1:
                    painter.setPen(QPen(QColor(series.get("color") or theme.ACCENT), 3))
                    painter.drawPoint(to_px(*points[0]))
                continue
            pen = QPen(QColor(series.get("color") or theme.ACCENT),
                       float(series.get("width", 1.6)))
            if series.get("dashed"):
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            path = QPainterPath()
            first = to_px(*points[0])
            path.moveTo(first)
            for x, y in points[1:]:
                path.lineTo(to_px(x, y))
            painter.drawPath(path)
            legend.append((str(series.get("name") or ""),
                           series.get("color") or theme.ACCENT))
        painter.setClipping(False)

        # 图例
        x = plot.left()
        painter.setFont(QFont("Microsoft YaHei UI", 8))
        for name, color in legend[:8]:
            painter.setPen(QPen(QColor(color), 3))
            painter.drawLine(QPointF(x, rect.top() + 10), QPointF(x + 14, rect.top() + 10))
            painter.setPen(QColor(theme.DIM))
            painter.drawText(QPointF(x + 19, rect.top() + 14), name)
            x += 26 + painter.fontMetrics().horizontalAdvance(name) + 14
        if self._normalize:
            painter.setPen(QColor(theme.DIM))
            painter.drawText(QRectF(plot.right() - 90, rect.top() + 2, 90, 16),
                             Qt.AlignRight, "各通道归一化")

    # ------------------------------------------------------------ 交互
    def wheelEvent(self, event) -> None:                     # noqa: N802
        if not self._series:
            return
        delta = event.angleDelta().y()
        if not delta:
            return
        factor = 1.15 if delta > 0 else 1 / 1.15
        self._zoom = max(1.0, min(40.0, self._zoom * factor))
        if self._zoom <= 1.001:
            self._center = 0.5
        else:
            pos = max(0.0, min(1.0, event.position().x() / max(1, self.width())))
            self._center = max(0.0, min(1.0, self._center * 0.6 + pos * 0.4))
        self.update()

    def mousePressEvent(self, event) -> None:                # noqa: N802
        if event.button() == Qt.LeftButton and self._zoom > 1.0:
            self._drag = (event.position().x(), self._center)
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:                 # noqa: N802
        if self._drag is None:
            return
        x0, center0 = self._drag
        dx = (event.position().x() - x0) / max(1, self.width())
        self._center = max(0.0, min(1.0, center0 - dx / self._zoom))
        self.update()

    def mouseReleaseEvent(self, event) -> None:              # noqa: N802
        self._drag = None
        self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, event) -> None:          # noqa: N802
        self._zoom = 1.0
        self._center = 0.5
        self.update()


class StepGantt(QWidget):
    """工步时序条：每步从开始到完成，颜色对应状态。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._steps: list[dict] = []
        self._total = 1.0
        self.setMinimumHeight(90)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_steps(self, steps: list[dict], total_s: float = 0.0) -> None:
        self._steps = [dict(s) for s in (steps or [])]
        ends = [float(s.get("done_at_s") or s.get("started_at_s") or 0.0)
                for s in self._steps]
        self._total = max(1.0, float(total_s or 0.0), max(ends) if ends else 1.0)
        self.setMinimumHeight(max(80, 22 + 26 * max(1, len(self._steps))))
        self.update()

    def paintEvent(self, event) -> None:                     # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(theme.PANEL))
        if not self._steps:
            painter.setPen(QColor(theme.DIM))
            painter.drawText(self.rect(), Qt.AlignCenter, "本轮没有工步数据")
            return
        left, right = 132, self.width() - 58
        top = 8
        row_h = 24
        painter.setFont(QFont("Microsoft YaHei UI", 8))
        for i, step in enumerate(self._steps):
            y = top + i * row_h
            name = str(step.get("name") or step.get("id") or "")
            painter.setPen(QColor(theme.DIM))
            painter.drawText(QRectF(2, y, left - 8, row_h),
                             Qt.AlignRight | Qt.AlignVCenter,
                             painter.fontMetrics().elidedText(
                                 name, Qt.ElideRight, left - 12))
            bar_y = y + 5
            bar_h = row_h - 10
            painter.setPen(QPen(QColor(theme.LINE), 1))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(QRectF(left, bar_y, max(10, right - left), bar_h))
            start = step.get("started_at_s")
            if start in (None, ""):
                painter.setPen(QColor(theme.DIM))
                painter.drawText(QRectF(left + 4, y, 90, row_h),
                                 Qt.AlignLeft | Qt.AlignVCenter, "未开始")
                continue
            start = max(0.0, float(start))
            done = step.get("done_at_s")
            end = float(done) if done not in (None, "") else start + float(
                step.get("elapsed") or 0.0)
            end = max(start, min(self._total, end))
            x0 = left + start / self._total * max(10, right - left)
            x1 = left + end / self._total * max(10, right - left)
            status = str(step.get("status") or "")
            color = {"ok": theme.DONE, "ng": theme.PENDING, "ing": theme.ACTIVE,
                     "wait": theme.IDLE, "skip": theme.IDLE}.get(status, theme.IDLE)
            if status == "ng" or step.get("tolerated"):
                color = theme.PENDING
            elif step.get("forced"):
                color = theme.WARN
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(QRectF(x0, bar_y, max(2.0, x1 - x0), bar_h), 3, 3)
            painter.setPen(QColor(theme.TEXT))
            text = f"{end - start:.1f}s" if end > start else status.upper()
            painter.drawText(QRectF(max(x1 + 4, left), y, 54, row_h),
                             Qt.AlignLeft | Qt.AlignVCenter, text)


class HBarChart(QWidget):
    """横向条形图：统计各工步耗时/直方图。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._items: list[tuple[str, float, str]] = []
        self._suffix = "s"
        self.setMinimumHeight(80)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_data(self, items: list[tuple], suffix: str = "s",
                 max_value: float | None = None) -> None:
        self._items = []
        for item in items or []:
            label, value = item[0], float(item[1])
            color = item[2] if len(item) > 2 else theme.ACCENT
            self._items.append((str(label), value, str(color)))
        self._suffix = suffix
        self._max = max_value or max((v for _l, v, _c in self._items), default=1.0)
        self._max = max(1e-6, float(self._max))
        self.setMinimumHeight(max(60, 14 + 22 * max(1, len(self._items))))
        self.update()

    def paintEvent(self, event) -> None:                     # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(theme.PANEL))
        if not self._items:
            painter.setPen(QColor(theme.DIM))
            painter.drawText(self.rect(), Qt.AlignCenter, "暂无统计")
            return
        left, right = 120, self.width() - 62
        row_h = 22
        painter.setFont(QFont("Microsoft YaHei UI", 8))
        for i, (label, value, color) in enumerate(self._items):
            y = 6 + i * row_h
            painter.setPen(QColor(theme.DIM))
            painter.drawText(QRectF(2, y, left - 8, row_h),
                             Qt.AlignRight | Qt.AlignVCenter,
                             painter.fontMetrics().elidedText(
                                 label, Qt.ElideRight, left - 12))
            width = max(2.0, (right - left) * value / self._max)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(QRectF(left, y + 5, width, row_h - 10), 2, 2)
            painter.setPen(QColor(theme.TEXT))
            painter.drawText(QRectF(right + 4, y, 58, row_h),
                             Qt.AlignLeft | Qt.AlignVCenter,
                             f"{value:.1f}{self._suffix}")

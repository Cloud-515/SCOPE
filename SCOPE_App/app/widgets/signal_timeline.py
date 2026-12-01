"""信号时间轴：按当前配方动态生成工步车道，滚动显示最近 N 秒。

横向是时间，纵向每个启用工步一条信号带；同时画阈值线与完成时刻，
便于值班时判断“为什么这一步还没完成”。车道不再写死，增删/停用工步
后自动跟随配方变化。
"""
from __future__ import annotations

from collections import deque

from PySide6.QtCore import QPointF, QRect, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import theme

LANE_COLORS = [theme.DONE, theme.ACTIVE, theme.ACCENT, theme.PENDING,
               theme.WARN, "#B48CFF", "#5AD0D0", "#FF9A62"]


class SignalTimeline(QWidget):
    """滚动显示当前配方各工步的实时信号。"""

    WINDOW_S = 60.0          # 默认时间轴窗口长度（秒）

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._samples: deque = deque(maxlen=4000)
        self._events: deque = deque(maxlen=60)
        self._lanes: list[dict] = []
        self._window_s = float(self.WINDOW_S)

    # ------------------------------------------------------------ 数据
    def set_recipe(self, recipe) -> None:
        """配方变化时重建车道；停用工步不占车道。"""
        lanes = []
        for index, step in enumerate(getattr(recipe, "steps", []) or [], start=1):
            if not getattr(step, "enabled", True):
                continue
            lanes.append(self._lane(
                str(step.id), str(step.step_key()),
                step.display_name(index), index, step))
        self._lanes = lanes
        self.clear()

    @staticmethod
    def _clamp(value) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.0

    def _lane(self, sid: str, key: str, name: str, index: int, step) -> dict:
        complete = getattr(step, "complete", None)
        mode = str(getattr(complete, "mode", "") or "")
        need = float(getattr(complete, "need", 1.0) or 1.0)
        threshold = self._clamp(need) if mode in ("coverage", "ratio") else 1.0
        return {"id": sid, "key": key, "name": name or sid,
                "color": LANE_COLORS[(index - 1) % len(LANE_COLORS)],
                "threshold": threshold}

    def _lanes_from_snapshot(self, steps) -> None:
        lanes = []
        for index, step in enumerate(steps, start=1):
            enabled = bool(getattr(step, "enabled", True))
            if not enabled:
                continue
            lanes.append({
                "id": str(step.id), "key": str(getattr(step, "key", "")),
                "name": str(getattr(step, "name", "") or step.id),
                "color": LANE_COLORS[(index - 1) % len(LANE_COLORS)],
                "threshold": 0.9,
            })
        self._lanes = lanes
        self._samples.clear()
        self._events.clear()

    def set_window(self, seconds: float) -> None:
        self._window_s = max(5.0, min(600.0, float(seconds)))
        self._maybe_trim()
        self.update()

    def clear(self) -> None:
        self._samples.clear()
        self._events.clear()
        self.update()

    # ------------------------------------------------------------ 数据
    def add_snapshot(self, snap) -> None:
        steps = [s for s in getattr(snap, "steps", []) if getattr(s, "enabled", True)]
        ids = [str(getattr(s, "id", "")) for s in steps]
        if not self._lanes or [lane["id"] for lane in self._lanes] != ids:
            self._lanes_from_snapshot(steps)
        values = {str(s.id): self._clamp(getattr(s, "progress", 0.0))
                  for s in steps}
        done = {str(s.id): getattr(s, "status", "") == "ok" for s in steps}
        self._samples.append((float(snap.t), values, done))
        for step in steps:
            if getattr(step, "status", "") == "ok" and float(
                    getattr(step, "marked_at", 0.0) or 0.0) > 0:
                at = float(step.marked_at)
                sid = str(step.id)
                if not any(abs(at - t) < 1e-6 and sid == ev_id
                           for t, ev_id in self._events):
                    self._events.append((at, sid))
        self._maybe_trim()
        self.update()

    def _maybe_trim(self) -> None:
        if not self._samples:
            return
        cutoff = self._samples[-1][0] - self._window_s * 1.4
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, event) -> None:                      # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.PANEL))
        # 左侧留出工步名的宽度，避免名字压到曲线上
        label_w = 168
        area = self.rect().adjusted(label_w, 6, -50, -16)
        if not self._lanes:
            painter.setPen(QColor(theme.DIM))
            painter.drawText(self.rect(), Qt.AlignCenter,
                             "当前配方没有启用的工步")
            return
        if not self._samples:
            painter.setPen(QColor(theme.DIM))
            painter.drawText(self.rect(), Qt.AlignCenter,
                             "开始检测后这里显示各工步信号")
            return

        t_end = self._samples[-1][0]
        t_start = max(0.0, t_end - self._window_s)
        span = max(1e-3, t_end - t_start)
        lane_h = area.height() / len(self._lanes)

        def px(t: float) -> float:
            return area.left() + (t - t_start) / span * area.width()

        label_font = QFont("Microsoft YaHei UI", 9)
        value_font = QFont("Consolas", 8)
        for i, lane in enumerate(self._lanes):
            top = area.top() + i * lane_h
            bottom = top + lane_h - 6
            color = lane["color"]
            # 车道底线
            painter.setPen(QPen(QColor(theme.LINE), 1))
            painter.drawLine(area.left(), int(bottom), area.right(), int(bottom))
            # 阈值线
            y_need = bottom - self._clamp(lane["threshold"]) * (lane_h - 12)
            painter.setPen(QPen(QColor(theme.DIM), 1, Qt.DashLine))
            painter.drawLine(area.left(), int(y_need), area.right(), int(y_need))
            # 曲线：按像素列抽稀，避免每帧画几千个点
            points = [(t, vals.get(lane["id"], 0.0))
                      for t, vals, _done in self._samples
                      if t >= t_start and lane["id"] in vals]
            stride = max(1, len(points) // max(1, int(area.width())))
            sampled = points[::stride]
            if sampled and sampled[-1][0] != points[-1][0]:
                sampled.append(points[-1])
            poly = QPolygonF()
            for t, value in sampled:
                poly.append(QPointF(px(t),
                                    bottom - self._clamp(value) * (lane_h - 12)))
            painter.setPen(QPen(QColor(color), 2))
            painter.drawPolyline(poly)
            # 车道名 + 当前值
            painter.setFont(label_font)
            painter.setPen(QColor(theme.DIM))
            fm = painter.fontMetrics()
            name = fm.elidedText(lane["name"], Qt.ElideRight,
                                 max(24, label_w - 16))
            painter.drawText(QRect(4, int(top), label_w - 10, int(lane_h)),
                             Qt.AlignLeft | Qt.AlignVCenter, name)
            painter.setFont(value_font)
            painter.setPen(QColor(color))
            last = self._samples[-1][1].get(lane["id"])
            if last is not None:
                painter.drawText(int(area.right() + 5), int(top + lane_h / 2),
                                 f"{last * 100:3.0f}%")

        # 完成时刻标记
        painter.setFont(value_font)
        for at, sid in self._events:
            if at < t_start:
                continue
            index = next((i for i, lane in enumerate(self._lanes)
                          if lane["id"] == sid), None)
            if index is None:
                continue
            top = area.top() + index * lane_h
            painter.setPen(QPen(QColor(self._lanes[index]["color"]), 1))
            painter.drawLine(int(px(at)), int(top),
                             int(px(at)), int(top + lane_h - 6))

        # 时间刻度
        painter.setPen(QColor(theme.DIM))
        painter.setFont(value_font)
        for k in range(0, 6):
            t = t_start + span * k / 5
            painter.drawLine(int(px(t)), area.bottom(), int(px(t)), area.bottom() + 3)
            painter.drawText(int(px(t)) - 12, self.height() - 3, f"{t:.0f}s")
        painter.setPen(QColor(theme.TEXT))
        painter.drawLine(int(px(t_end)), area.top(), int(px(t_end)), area.bottom())

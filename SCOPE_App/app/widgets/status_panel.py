"""左侧状态面板：本件节拍 KPI、系统状态（帧率/跟踪/耗时）、报警列表。"""
from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QVBoxLayout, QWidget)

from .. import theme
from .common import BarRow, Card, StatRow, mono_label


class KpiTile(QWidget):
    def __init__(self, label: str, value: str = "—", color: str = theme.TEXT, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(1)
        self.value = mono_label(value, size=theme.TYPE["clock"], color=color)
        self.label = QLabel(label)
        self.label.setProperty("role", "kpiLabel")
        v.addWidget(self.value)
        v.addWidget(self.label)
        self._last_text: str | None = None
        self._last_color: str | None = None

    def set_value(self, text: str, color: str = theme.TEXT) -> None:
        text = str(text)
        if text != self._last_text:
            self._last_text = text
            self.value.setText(text)
        if color != self._last_color:
            self._last_color = color
            self.value.setStyleSheet(
                f"font-family:{theme.MONO};font-size:{theme.TYPE['clock']}px;color:{color};"
                "background:transparent;")


class StatusPanel(QWidget):
    """实时监控页左栏。"""

    MAX_ALARMS = 60

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # ---- 节拍 KPI
        self.cycle_card = Card("本件节拍")
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        self.k_cycle = KpiTile("已用时", "—", theme.ACTIVE)
        self.k_steps = KpiTile("完成工步", "0 / 0")
        self.k_rings = KpiTile("焊环画线", "0 / 0")
        self.k_alarms = KpiTile("报警", "0", theme.DIM)
        self.k_result = KpiTile("本件结果", "—", theme.DIM)
        self.k_manual = KpiTile("人工确认", "0", theme.DIM)
        grid.addWidget(self.k_cycle, 0, 0)
        grid.addWidget(self.k_steps, 0, 1)
        grid.addWidget(self.k_rings, 1, 0)
        grid.addWidget(self.k_alarms, 1, 1)
        grid.addWidget(self.k_result, 2, 0)
        grid.addWidget(self.k_manual, 2, 1)
        self.cycle_card.body.addLayout(grid)
        self.cycle_card.set_sub("等待开始")
        layout.addWidget(self.cycle_card)

        # ---- 系统状态
        self.sys_card = Card("系统状态")
        self.r_fps = StatRow("处理帧率", "—")
        self.r_track = StatRow("跟踪", "—")
        self.b_fps = BarRow("帧率", maximum=30.0)
        self.b_track = BarRow("跟踪", maximum=40.0, )
        self.b_detect = BarRow("检测", maximum=60.0)
        self.b_render = BarRow("绘制", maximum=60.0)
        for widget in (self.r_fps, self.r_track, self.b_fps, self.b_track,
                       self.b_detect, self.b_render):
            self.sys_card.body.addWidget(widget)
        layout.addWidget(self.sys_card)

        # ---- 视角状态（多相机时显示）
        self.views_card = Card("视角状态")
        self.views_list = QListWidget()
        self.views_list.setFrameShape(QListWidget.NoFrame)
        self.views_list.setStyleSheet(
            f"QListWidget{{background:transparent;border:none;font-size:{theme.TYPE['caption']}px;}}")
        self.views_list.setMinimumHeight(40)
        self.views_card.body.addWidget(self.views_list)
        self.views_card.setVisible(False)
        self._view_ids: list = []
        layout.addWidget(self.views_card)

        # ---- 报警
        self.alarm_card = Card("报警")
        self.alarm_list = QListWidget()
        self.alarm_list.setFrameShape(QListWidget.NoFrame)
        self.alarm_list.setStyleSheet(
            f"QListWidget{{background:transparent;border:none;font-size:{theme.TYPE['caption']}px;}}")
        self.alarm_list.setMinimumHeight(90)
        self.alarm_card.body.addWidget(self.alarm_list)
        self._alarm_count = 0
        self._add_alarm_placeholder()
        layout.addWidget(self.alarm_card, 1)

    def _add_alarm_placeholder(self) -> None:
        item = QListWidgetItem("暂无报警")
        item.setForeground(QColor(theme.DIM))
        self.alarm_list.addItem(item)

    # ------------------------------------------------------------ 更新
    def update_snapshot(self, snap) -> None:
        self.k_cycle.set_value(f"{snap.cycle_time:5.1f}s",
                               theme.DONE if snap.finished else theme.ACTIVE)
        done = sum(1 for s in snap.steps if s.status == "ok")
        total = sum(1 for s in snap.steps if s.enabled)
        self.k_steps.set_value(f"{done} / {total}")
        self.k_rings.set_value(f"{snap.marked} / {snap.rings}")
        self.k_alarms.set_value(str(self._alarm_count),
                                theme.WARN if self._alarm_count else theme.DIM)
        required = [s for s in snap.steps if s.enabled and s.required]
        if required and all(s.status == "ok" for s in required):
            result, result_color = "OK", theme.DONE
        elif any(s.status in ("ng", "wait", "ing") for s in required):
            result, result_color = ("NG" if any(s.tolerated or s.status == "ng"
                                               for s in required) else "进行中"), \
                (theme.PENDING if any(s.tolerated or s.status == "ng"
                                      for s in required) else theme.ACTIVE)
        else:
            result, result_color = "—", theme.DIM
        self.k_result.set_value(result, result_color)
        manual_n = sum(1 for s in snap.steps if getattr(s, "manual", False))
        self.k_manual.set_value(str(manual_n), theme.WARN if manual_n else theme.DIM)
        current = next((s.name for s in snap.steps if s.status == "ing"), "")
        self.cycle_card.set_sub(current[:26] if current else
                                ("工序全部完成" if snap.finished else "等待开始"))

        self.r_fps.set_value(f"{snap.fps:4.1f} FPS")
        self.r_track.set_value(f"{snap.inliers:4d} 内点 · 缩放 {snap.track_scale:.3f}",
                               theme.DONE if snap.track_ok else theme.BLOCK)
        views = list(getattr(snap, "views", []) or [])
        self.views_card.setVisible(len(views) > 1)
        if len(views) > 1:
            ids = [str(v.id) for v in views]
            if ids != self._view_ids:
                self._view_ids = ids
                self.views_list.clear()
                for _ in ids:
                    self.views_list.addItem(QListWidgetItem(""))
            for i, vs in enumerate(views):
                item = self.views_list.item(i)
                if item is None:
                    continue
                fps = float(getattr(vs, "fps", 0.0) or snap.fps or 0.0)
                if vs.failed or vs.stale:
                    state, color = "信号中断", theme.BLOCK
                elif not vs.track_ok:
                    state, color = "跟踪丢失", theme.WARN
                else:
                    state, color = "正常", theme.DONE
                item.setText(f"{vs.name or vs.id}  {fps:4.1f}FPS  "
                             f"{int(getattr(vs, 'inliers', 0)):3d}内点  {state}")
                item.setForeground(QColor(color))
        t = snap.timings
        self.b_fps.set_value(snap.fps, f"{snap.fps:.1f}",
                             theme.DONE if snap.fps >= 10 else theme.WARN)
        self.b_track.set_value(t.get("track", 0.0), f"{t.get('track', 0):.0f}ms")
        self.b_detect.set_value(t.get("detect", 0.0), f"{t.get('detect', 0):.0f}ms")
        self.b_render.set_value(t.get("render", 0.0), f"{t.get('render', 0):.0f}ms")

    def add_alarm(self, level: str, text: str) -> None:
        if (self.alarm_list.count() == 1
                and self.alarm_list.item(0).text() == "暂无报警"):
            self.alarm_list.clear()
        color = {"critical": theme.BLOCK, "warning": theme.WARN}.get(level, theme.DIM)
        stamp = datetime.now().strftime("%H:%M:%S")
        item = QListWidgetItem(f"{stamp}  {text}")
        item.setForeground(QColor(color))
        self.alarm_list.insertItem(0, item)
        while self.alarm_list.count() > self.MAX_ALARMS:
            self.alarm_list.takeItem(self.alarm_list.count() - 1)
        self._alarm_count += 1
        self.alarm_list.setMinimumHeight(min(240, 26 + 18 * self.alarm_list.count()))

    def clear_alarms(self) -> None:
        self.alarm_list.clear()
        self._alarm_count = 0
        self._add_alarm_placeholder()

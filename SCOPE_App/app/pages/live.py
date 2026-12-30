"""实时监控页：画布 + 工步清单 + 状态面板 + 信号时间轴。"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QMenu,
                               QPushButton, QSizePolicy, QSplitter,
                               QStackedWidget, QVBoxLayout, QWidget)

from .. import theme
from ..widgets.common import Card
from ..widgets.signal_timeline import SignalTimeline
from ..widgets.status_panel import StatusPanel
from ..widgets.step_panel import StepPanel
from ..widgets.video_view import VideoView

VIEW_LABELS = [("raw", "原帧+叠加"), ("stable", "矫正视图"), ("both", "双视图")]
OVERLAYS = [("zones", "工件平面/长边/角位"), ("rings", "焊环"),
            ("labels", "数值标签"), ("panel", "信息面板"), ("heat", "热力图")]


class LivePage(QWidget):
    """实时监控页。"""

    viewChanged = Signal(str)
    overlayChanged = Signal(dict)
    loopChanged = Signal(bool)
    nextCycleRequested = Signal()
    manualConfirmRequested = Signal(str)
    pickFileRequested = Signal()
    pickCameraRequested = Signal()
    useStationSourceRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        layout.addWidget(self._build_toolbar())

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(True)
        self.status = StatusPanel()
        self.status.setMinimumWidth(190)
        splitter.addWidget(self.status)
        splitter.addWidget(self._build_center())
        self.steps = StepPanel()
        self.steps.setMinimumWidth(220)
        self.steps.manualConfirmRequested.connect(
            self.manualConfirmRequested.emit)
        splitter.addWidget(self.steps)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([200, 560, 260])
        layout.addWidget(splitter, 1)

    # ------------------------------------------------------------ 工具条
    def _build_toolbar(self) -> QWidget:
        bar = QFrame()
        bar.setStyleSheet(f"background:{theme.PANEL2};border-bottom:1px solid {theme.LINE};")
        h = QHBoxLayout(bar)
        h.setContentsMargins(10, 6, 10, 6)
        h.setSpacing(6)

        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        for i, (key, label) in enumerate(VIEW_LABELS):
            btn = QPushButton(label)
            btn.setProperty("role", "tool")
            btn.setCheckable(True)
            btn.setChecked(i == 0)
            btn.clicked.connect(lambda _=False, k=key: self.viewChanged.emit(k))
            self.view_group.addButton(btn, i)
            h.addWidget(btn)
        h.addSpacing(14)

        self.btn_overlays = QPushButton("叠加图层 ▾")
        self.btn_overlays.setProperty("role", "tool")
        self.btn_overlays.setToolTip("控制画面上显示的辅助信息")
        overlay_menu = QMenu(self.btn_overlays)
        self.overlay_actions: dict[str, QAction] = {}
        for key, label in OVERLAYS:
            act = QAction(label, self)
            act.setCheckable(True)
            act.setChecked(True)
            act.toggled.connect(self._emit_overlays)
            overlay_menu.addAction(act)
            self.overlay_actions[key] = act
        self.btn_overlays.setMenu(overlay_menu)
        h.addWidget(self.btn_overlays)

        self.btn_show_status = QPushButton("状态面板")
        self.btn_show_status.setProperty("role", "tool")
        self.btn_show_status.setCheckable(True)
        self.btn_show_status.setChecked(True)
        self.btn_show_status.setToolTip("显示 / 隐藏左侧状态面板，给画布留更多空间")
        self.btn_show_status.toggled.connect(lambda v: self.status.setVisible(v))
        h.addWidget(self.btn_show_status)
        self.btn_show_steps = QPushButton("工步面板")
        self.btn_show_steps.setProperty("role", "tool")
        self.btn_show_steps.setCheckable(True)
        self.btn_show_steps.setChecked(True)
        self.btn_show_steps.setToolTip("显示 / 隐藏右侧工步清单，给画布留更多空间")
        self.btn_show_steps.toggled.connect(lambda v: self.steps.setVisible(v))
        h.addWidget(self.btn_show_steps)

        h.addStretch(1)
        self.loop_box = QCheckBox("循环播放")
        self.loop_box.stateChanged.connect(
            lambda _: self.loopChanged.emit(self.loop_box.isChecked()))
        h.addWidget(self.loop_box)
        self.btn_next_cycle = QPushButton("结束本件 / 下一件")
        self.btn_next_cycle.setProperty("role", "tool")
        self.btn_next_cycle.setEnabled(False)
        self.btn_next_cycle.setToolTip(
            "实时相机换工件时使用：结束当前记录并清空检测基线，下一帧开始新一件。")
        self.btn_next_cycle.clicked.connect(self.nextCycleRequested.emit)
        h.addWidget(self.btn_next_cycle)
        return bar

    def _emit_overlays(self, *_args) -> None:
        self.overlayChanged.emit(self.overlay_flags())

    def overlay_flags(self) -> dict:
        return {key: act.isChecked() for key, act in self.overlay_actions.items()}

    # ------------------------------------------------------------ 中央
    def _build_center(self) -> QWidget:
        center = QWidget()
        v = QVBoxLayout(center)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(8)

        self.view_stack = QStackedWidget()
        self.view_stack.addWidget(self._build_empty_state())
        self.view_stack.addWidget(self._build_views())
        v.addWidget(self.view_stack, 1)

        self.timeline_card = Card("信号时间轴")
        self.timeline_card.add_collapse_button(True)
        self.timeline = SignalTimeline()
        self.cb_timeline = QComboBox()
        for label, seconds in (("30s", 30), ("60s", 60), ("120s", 120)):
            self.cb_timeline.addItem(label, seconds)
        self.cb_timeline.currentIndexChanged.connect(
            lambda _i: self.timeline.set_window(
                float(self.cb_timeline.currentData() or 60)))
        self.cb_timeline.setCurrentIndex(1)
        if self.timeline_card.head_layout is not None:
            self.timeline_card.head_layout.addWidget(self.cb_timeline)
        self.timeline_card.body.addWidget(self.timeline)
        v.addWidget(self.timeline_card)
        return center

    def _build_empty_state(self) -> QWidget:
        """未选视频源时的引导页：先选源，再点「开始检测」才识别。"""
        host = QWidget()
        outer = QVBoxLayout(host)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addStretch(1)

        box = QFrame()
        box.setObjectName("Card")
        box.setMaximumWidth(560)
        inner = QVBoxLayout(box)
        inner.setContentsMargins(28, 24, 28, 24)
        inner.setSpacing(10)

        title = QLabel("尚未选择视频源")
        title.setAlignment(Qt.AlignCenter)
        title.setProperty("role", "h2")
        title.setStyleSheet("background:transparent;")
        inner.addWidget(title)

        hint = QLabel("导入一段工件视频，或接入摄像头；\n"
                      "选好之后点「开始检测」才会开始识别。")
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet(f"color:{theme.DIM};background:transparent;")
        inner.addWidget(hint)
        inner.addSpacing(6)

        row = QHBoxLayout()
        row.addStretch(1)
        btn_file = QPushButton("导入视频文件")
        btn_file.setProperty("role", "primary")
        btn_file.clicked.connect(self.pickFileRequested.emit)
        btn_cam = QPushButton("使用摄像头")
        btn_cam.clicked.connect(self.pickCameraRequested.emit)
        row.addWidget(btn_file)
        row.addWidget(btn_cam)
        row.addStretch(1)
        inner.addLayout(row)

        inner.addSpacing(4)
        self.empty_source_label = QLabel("工位当前配置的视频源：—")
        self.empty_source_label.setAlignment(Qt.AlignCenter)
        self.empty_source_label.setProperty("role", "caption")
        self.empty_source_label.setStyleSheet("background:transparent;")
        inner.addWidget(self.empty_source_label)
        btn_station = QPushButton("直接用工位配置的视频源")
        btn_station.setProperty("role", "tool")
        btn_station.clicked.connect(self.useStationSourceRequested.emit)
        wrap = QHBoxLayout()
        wrap.addStretch(1)
        wrap.addWidget(btn_station)
        wrap.addStretch(1)
        inner.addLayout(wrap)

        center = QHBoxLayout()
        center.addStretch(1)
        center.addWidget(box)
        center.addStretch(1)
        outer.addLayout(center)
        outer.addStretch(1)
        return host

    def _build_views(self) -> QWidget:
        single = QWidget()
        vh = QHBoxLayout(single)
        vh.setContentsMargins(0, 0, 0, 0)
        vh.setSpacing(8)
        self.view_raw = VideoView("等待开始检测…")
        self.view_rect = VideoView("矫正视图")
        self.view_rect.setVisible(False)
        vh.addWidget(self.view_raw, 1)
        vh.addWidget(self.view_rect, 1)

        self.multi_page = QWidget()
        self.multi_grid = QGridLayout(self.multi_page)
        self.multi_grid.setContentsMargins(0, 0, 0, 0)
        self.multi_grid.setSpacing(6)
        self.tiles: dict[str, VideoView] = {}
        self.tile_labels: dict[str, QLabel] = {}
        self._tile_ids: tuple = ()

        self.views_stack = QStackedWidget()
        self.views_stack.addWidget(single)
        self.views_stack.addWidget(self.multi_page)
        return self.views_stack

    # ------------------------------------------------------------ 状态切换
    def _set_video_controls_enabled(self, enabled: bool) -> None:
        for btn in self.view_group.buttons():
            btn.setEnabled(enabled)
        for act in self.overlay_actions.values():
            act.setEnabled(enabled)
        self.btn_overlays.setEnabled(enabled)
        self.loop_box.setEnabled(enabled)

    def set_station_source(self, station_source: str = "") -> None:
        """只更新引导页上的“工位当前配置的视频源”，不切换显示页面。"""
        if hasattr(self, "empty_source_label"):
            self.empty_source_label.setText(
                f"工位当前配置的视频源：{station_source or '—'}")

    def show_empty_state(self, station_source: str = "") -> None:
        self.set_station_source(station_source)
        self.view_stack.setCurrentIndex(0)
        if hasattr(self, "views_stack"):
            self.views_stack.setCurrentIndex(0)
        self.timeline_card.setVisible(False)
        self._set_video_controls_enabled(False)

    def show_video(self) -> None:
        self.view_stack.setCurrentIndex(1)
        self.timeline_card.setVisible(True)
        self._set_video_controls_enabled(True)

    def is_showing_video(self) -> bool:
        return self.view_stack.currentIndex() == 1

    def set_stream_state(self, state: str, age_s: float = 0.0) -> None:
        """画面状态角标：waiting / live / paused / stale / stopped。

        ``age_s`` 是最后一帧距今的秒数；只用于 stale / stopped。
        """
        if state == "live":
            note, color, age = "", "#C9D6E3", None
        elif state == "waiting":
            note, color, age = "正在打开视频源…", "#FFC857", None
        elif state == "paused":
            note, color, age = "已暂停", "#FFC857", None
        elif state == "stale":
            note, color, age = "信号中断 · 自动重连中", "#FF6B6B", age_s
        elif state == "stopped":
            note, color, age = "已停止", "#C9D6E3", age_s
        else:
            return
        for view in (self.view_raw, self.view_rect):
            view.set_state_note(note, color, age)
        for tile in getattr(self, "tiles", {}).values():
            tile.set_state_note(note, color, age)

    # ------------------------------------------------------------ 更新
    def _ensure_tiles(self, views) -> None:
        ids = tuple(str(getattr(v, "id", "")) for v in views)
        if ids == self._tile_ids and self.tiles:
            return
        while self.multi_grid.count():
            item = self.multi_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.tiles.clear()
        self.tile_labels.clear()
        self._tile_ids = ids
        for i, vs in enumerate(views):
            box = QFrame()
            box.setObjectName("Card")
            v = QVBoxLayout(box)
            v.setContentsMargins(4, 4, 4, 4)
            v.setSpacing(3)
            lab = QLabel(f"{getattr(vs, 'name', '') or vs.id}")
            lab.setStyleSheet(f"color:{theme.TEXT};background:transparent;")
            tile = VideoView("等待画面…")
            v.addWidget(lab)
            v.addWidget(tile, 1)
            self.multi_grid.addWidget(box, i // 2, i % 2)
            self.tiles[str(vs.id)] = tile
            self.tile_labels[str(vs.id)] = lab
        btn = self.view_group.button(2)      # “双视图”在多视角下不适用
        if btn is not None:
            btn.setEnabled(False)

    def set_snapshot(self, snap) -> None:
        if self.view_stack.currentIndex() == 0:
            self.show_video()                 # 第一帧到达就切到画面
        views = list(getattr(snap, "views", []) or [])
        if len(views) > 1:
            self.views_stack.setCurrentIndex(1)
            self._ensure_tiles(views)
            mode = self.current_view()
            for vs in views:
                tile = self.tiles.get(str(vs.id))
                lab = self.tile_labels.get(str(vs.id))
                if tile is None:
                    continue
                img = vs.rect if (mode == "stable" and vs.rect is not None) \
                    else vs.canvas
                if vs.stale or vs.failed:
                    tile.set_state_note("信号中断", theme.BLOCK)
                elif img is not None:
                    tile.set_frame(img)
                if lab is not None:
                    if vs.stale or vs.failed:
                        state, color = "信号中断", theme.BLOCK
                    elif not vs.track_ok:
                        state, color = "跟踪丢失", theme.WARN
                    else:
                        state, color = "跟踪正常", theme.DONE
                    fps = float(getattr(vs, "fps", 0.0) or snap.fps or 0.0)
                    lab.setText(f"{vs.name or vs.id} · {fps:.1f}FPS · "
                                f"{int(getattr(vs, 'inliers', 0))}内点 · {state}")
                    lab.setStyleSheet(
                        f"color:{color};background:transparent;font-size:{theme.TYPE['caption']}px;")
        else:
            self.views_stack.setCurrentIndex(0)
            view = self.current_view()
            if view in ("raw", "both"):
                self.view_raw.set_frame(snap.canvas)
            if view in ("stable", "both"):
                self.view_rect.set_frame(snap.rect)
        self.status.update_snapshot(snap)
        self.steps.update_snapshot(snap)
        self.timeline.add_snapshot(snap)

    def current_view(self) -> str:
        btn = self.view_group.checkedButton()
        if btn is None:
            return "raw"
        return VIEW_LABELS[self.view_group.id(btn)][0]

    def set_view(self, view: str) -> None:
        for i, (key, _) in enumerate(VIEW_LABELS):
            if key == view:
                btn = self.view_group.button(i)
                if btn is not None:
                    btn.setChecked(True)
                break
        multi = getattr(self, "views_stack", None) is not None \
            and self.views_stack.currentIndex() == 1
        if multi:
            return
        self.view_raw.setVisible(view in ("raw", "both"))
        self.view_rect.setVisible(view in ("stable", "both"))

    def set_overlays(self, flags: dict) -> None:
        """设置页/配置文件改动后同步叠加开关，且不再触发一轮信号。"""
        for key, act in self.overlay_actions.items():
            if key in flags:
                act.blockSignals(True)
                act.setChecked(bool(flags[key]))
                act.blockSignals(False)

    def set_recipe(self, recipe) -> None:
        self.steps.set_recipe(recipe)
        self.timeline.set_recipe(recipe)

    def add_alarm(self, level: str, text: str) -> None:
        self.status.add_alarm(level, text)

    def clear_alarms(self) -> None:
        self.status.clear_alarms()

    def reset_signals(self) -> None:
        self.timeline.clear()

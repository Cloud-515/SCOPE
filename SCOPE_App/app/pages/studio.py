"""主程序内的配置台分页（Qt 原生）。

功能边界
--------
* **框编辑**：参考帧上拖框体/手柄，缩放、平移、撤销/重做、点四点画工件顶面；
* **试跑预览**：后台 ``StudioRuntime`` 跑一段，可暂停后直接拖框；
* **同步**：松手自动保存 ``config/studio.json``，并按组名/行列号把框写回
  ``config/calib/<id>.json``；主程序会重载标定，必要时重启检测；
* 检测方式/参数、工步流程、目标定位、阵列克隆等高级项仍在独立配置台
  （顶栏「完整配置台」）里改——本页不重复实现，避免两套逻辑漂移。

监控分页保持只读，不提供拖拽；拖拽只在本页发生。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFrame, QHBoxLayout, QHeaderView, QLabel,
                               QListWidget, QListWidgetItem, QMenu, QMessageBox,
                               QPushButton, QSplitter, QTabWidget, QToolButton,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout,
                               QWidget)

from scope.detector_blocks import BLOCKS
from scope.region_edit import bbox
from scope.runtime import log_exception
from scope.studio_core import Region, StudioConfig
from scope.studio_sync import apply_studio_sync, same_reference

from .. import theme
from ..services.studio_run import ProductionRunWorker
from ..widgets.common import ElidedLabel
from ..widgets.region_canvas import RegionCanvas


def _short_region_name(name: str, group_name: str) -> str:
    """区域列表里组名已经单列，名称去掉重复的组名前缀。"""
    prefix = f"{group_name} " if group_name else ""
    if prefix and name.startswith(prefix):
        return name[len(prefix):]
    return name


class StudioPage(QWidget):
    """配置台分页：框编辑 + 试跑 + 同步到主程序标定。"""

    def __init__(self, store, main_window=None, parent=None) -> None:
        super().__init__(parent)
        self.store = store
        self.main = main_window
        self.workspace = Path(store.root).parent
        self.studio_path = Path(store.root) / "studio.json"
        self.cfg: StudioConfig = self._load_config()
        try:
            self.cfg.text_renderer()      # 预加载 PIL/中文字体，避免在试跑 QThread 里首次 import
        except Exception:
            pass
        self._reference_bgr = None
        self._selected: Region | None = None
        self._group = None
        self._history: list = []
        self._redo_stack: list = []
        self._dirty = False
        self._plane_pts: list = []
        self._geometry_view = ""       # 最近一次几何编辑时的目标视角
        self._geometry_ref = ""        # 编辑时使用的参考帧
        self._selecting = False
        self._syncing = False
        self._pending_sync = False
        self.worker: ProductionRunWorker | None = None
        self._zombies: list = []      # 停止超时、仍在收尾的试跑线程
        self._loaded_mtime = self._studio_mtime()

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.timeout.connect(self._save)
        self._sync_timer = QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.timeout.connect(lambda: self._sync_to_calib(manual=False))
        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll_worker)
        self._file_timer = QTimer(self)
        self._file_timer.timeout.connect(self._check_studio_file)
        self._file_timer.start(2000)
        self._save_note = "自动保存已开启"
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.timeout.connect(self._restore_status)

        self._build_ui()
        self._bind_canvas()
        self.refresh_calib_views()
        self._load_reference()
        self._refresh_all()
        self.refresh_production_badge()
        self._geometry_view = str(self.cb_calib_view.currentData() or "")
        self._geometry_ref = str(self.cfg.reference_image or "")

    # ================================================================ 标定视角
    def refresh_calib_views(self) -> None:
        calib = getattr(self.main, "calib", None) if self.main is not None else None
        ids = calib.view_ids() if calib is not None else []
        current = str(self.cb_calib_view.currentData() or "")
        if [self.cb_calib_view.itemData(i)
                for i in range(self.cb_calib_view.count())] == ids:
            return
        self.cb_calib_view.blockSignals(True)
        self.cb_calib_view.clear()
        for vid in ids:
            view = calib.view(vid) if calib is not None else None
            name = str(getattr(view, "name", "") or "")
            self.cb_calib_view.addItem(f"{vid} {name}".strip(), vid)
        idx = self.cb_calib_view.findData(current)
        self.cb_calib_view.setCurrentIndex(max(0, idx))
        self.cb_calib_view.blockSignals(False)
        self.cb_calib_view.setVisible(bool(ids))

    def _on_calib_view_changed(self, _index: int) -> None:
        calib = getattr(self.main, "calib", None) if self.main is not None else None
        vid = str(self.cb_calib_view.currentData() or "")
        view = calib.view(vid) if calib is not None else None
        if view is None:
            return
        if self._geometry_view and self._geometry_view != vid:
            self._status(
                f"注意：当前区域集是在视角 {self._geometry_view} 下编辑的；"
                f"同步到 {vid} 前会要求确认")
        ref = str(getattr(view, "reference_image", "") or "")
        if ref:
            self.cfg.reference_image = ref
            self._load_reference()
            self._status(f"已载入视角 {vid} 的参考帧图片")
        else:
            self._status(
                f"视角 {vid} 还没有参考帧图片；请先在工位页「抓取参考帧」，"
                "或打开一段该相机的视频取帧")

    def _studio_mtime(self) -> float:
        try:
            return self.studio_path.stat().st_mtime
        except OSError:
            return 0.0

    # ================================================================ 数据
    def _load_config(self) -> StudioConfig:
        if self.studio_path.exists():
            try:
                return StudioConfig.load(str(self.studio_path))
            except Exception as exc:                   # noqa: BLE001
                log_exception("SCOPE_App", type(exc), exc, exc.__traceback__)
        roi = Path(self.store.root) / "roi.json"
        if roi.exists():
            try:
                return StudioConfig.from_roi_json(str(roi))
            except Exception:
                pass
        return StudioConfig()

    def _video_path(self) -> str:
        p = Path(str(self.cfg.video))
        if p.is_absolute():
            return str(p)
        return str((self.workspace / p).resolve())

    def _find_region(self, rid: str):
        for r in self.cfg.regions:
            if r.id == rid:
                return r
        return None

    def _restore_region(self, snapshot: dict):
        """按快照恢复区域（撤销删除/重做新增），同 id 已存在则直接返回。"""
        rid = str(snapshot.get("id") or "")
        existing = self._find_region(rid)
        if existing is not None:
            return existing
        try:
            r = Region.from_dict(snapshot)
        except Exception:                              # noqa: BLE001
            return None
        self.cfg.regions.append(r)
        return r

    # ================================================================ 界面
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_taskbar())
        root.addWidget(self._build_context_strip())

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(1)
        self.canvas = RegionCanvas()
        self.canvas.setProperty("role", "studioCanvas")
        self.canvas.installEventFilter(self)
        split.addWidget(self.canvas)
        self._build_canvas_tools()

        right = QWidget()
        right.setMinimumWidth(360)
        right.setMaximumWidth(470)
        rv = QVBoxLayout(right)
        rv.setContentsMargins(8, 8, 8, 8)
        rv.setSpacing(6)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_region_tab(), "区域")
        self.tabs.addTab(self._build_group_tab(), "区域组")
        rv.addWidget(self.tabs, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([900, 360])
        root.addWidget(split, 1)

    @staticmethod
    def _sep() -> QFrame:
        f = QFrame()
        f.setObjectName("StudioSep")
        f.setFixedSize(1, 18)
        return f

    def _build_taskbar(self) -> QWidget:
        """自适应任务栏：宽窗口单行，窄窗口自动拆成两行。

        控件不写死在某一行的布局里，``_layout_taskbar`` 按当前宽度重排；
        这样默认窗口能省回一行高度，缩窄时也不会出现控件互相压字。
        """
        self._taskbar = QFrame()
        self._taskbar.setObjectName("StudioTaskBar")
        v = QVBoxLayout(self._taskbar)
        v.setContentsMargins(10, 5, 10, 5)
        v.setSpacing(5)

        self._taskbar_row1_host = QWidget(self._taskbar)
        self._taskbar_row1 = QHBoxLayout(self._taskbar_row1_host)
        self._taskbar_row1.setContentsMargins(0, 0, 0, 0)
        self._taskbar_row1.setSpacing(6)
        self._taskbar_row2_host = QWidget(self._taskbar)
        self._taskbar_row2 = QHBoxLayout(self._taskbar_row2_host)
        self._taskbar_row2.setContentsMargins(0, 0, 0, 0)
        self._taskbar_row2.setSpacing(6)
        v.addWidget(self._taskbar_row1_host)
        v.addWidget(self._taskbar_row2_host)

        self.btn_source = QPushButton("参考源")
        self.btn_source.setObjectName("StudioSource")
        self.btn_source.setProperty("role", "tool")
        self.btn_source.setFixedWidth(205)
        self.btn_source.setToolTip("打开视频，或打开工位页抓拍的参考帧图片")
        source_menu = QMenu(self.btn_source)
        source_menu.addAction("打开视频…", self._choose_video)
        source_menu.addAction("打开参考帧图片…", self._choose_reference_image)
        self.btn_source.setMenu(source_menu)

        self._taskbar_ref_label = QLabel("参考帧")
        self.spin_ref = QDoubleSpinBox()
        self.spin_ref.setRange(0.0, 99999.0)
        self.spin_ref.setDecimals(2)
        self.spin_ref.setSingleStep(0.1)
        self.spin_ref.setValue(float(self.cfg.reference_time))
        self.spin_ref.setSuffix(" s")
        self.spin_ref.setFixedWidth(78)
        self.btn_frame = QPushButton("取帧")
        self.btn_frame.setProperty("role", "tool")
        self.btn_frame.clicked.connect(self._reload_reference)
        self._taskbar_sep_ref = self._sep()
        self._taskbar_view_label = QLabel("视角")
        self.cb_calib_view = QComboBox()
        self.cb_calib_view.setMinimumWidth(118)
        self.cb_calib_view.setToolTip(
            "选择要同步到标定的视角；切换后若该视角有抓拍参考帧，会自动载入。")
        self.cb_calib_view.currentIndexChanged.connect(self._on_calib_view_changed)
        self._taskbar_sep_view = self._sep()

        self.btn_run = QPushButton("试跑")
        self.btn_run.setProperty("role", "tryrun")
        self.btn_run.setToolTip("用顶栏选中的生产配方在本页试跑，不影响生产检测")
        self.btn_run.clicked.connect(self._start_run)
        self.btn_pause = QPushButton("暂停")
        self.btn_pause.setProperty("role", "tool")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(lambda: self._pause_run(True))
        self.btn_stop_run = QPushButton("停止")
        self.btn_stop_run.setProperty("role", "tool")
        self.btn_stop_run.setEnabled(False)
        self.btn_stop_run.clicked.connect(self._stop_run)
        self.btn_undo = QPushButton("撤销")
        self.btn_undo.setProperty("role", "tool")
        self.btn_undo.clicked.connect(self._undo)
        self.btn_redo = QPushButton("重做")
        self.btn_redo.setProperty("role", "tool")
        self.btn_redo.clicked.connect(self._redo)

        self.btn_sync = QPushButton("同步标定")
        self.btn_sync.setProperty("role", "primary")
        self.btn_sync.setToolTip("把本页的框写回主程序标定，必要时重启检测")
        self.btn_sync.clicked.connect(lambda: self._sync_to_calib(manual=True))

        self.btn_more = QPushButton("更多 ▾")
        self.btn_more.setObjectName("StudioMore")
        self.btn_more.setProperty("role", "tool")
        self.btn_more.setToolTip("保存、重新载入、适应窗口、运行前检查、高级实验台")
        more_menu = QMenu(self.btn_more)
        more_menu.addAction("保存", self._save)
        more_menu.addAction("重新载入", self._reload_config)
        more_menu.addSeparator()
        more_menu.addAction("适应窗口", self.canvas_fit)
        more_menu.addAction("运行前检查", self._run_preflight)
        more_menu.addAction("高级实验台…", self._open_full_studio)
        self.btn_more.setMenu(more_menu)

        self._taskbar_compact = False
        self._layout_taskbar(False)
        self._taskbar_single_min = (
            self._taskbar_row1.minimumSize().width() + 20)
        self._apply_taskbar_compact()
        self._update_source_button()
        return self._taskbar

    def _layout_taskbar(self, compact: bool) -> None:
        rows = (self._taskbar_row1, self._taskbar_row2)
        for row in rows:
            while row.count():
                item = row.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setParent(self._taskbar)
        r1, r2 = self._taskbar_row1, self._taskbar_row2
        r1.addWidget(self.btn_source)
        r1.addWidget(self._taskbar_ref_label)
        r1.addWidget(self.spin_ref)
        r1.addWidget(self.btn_frame)
        if compact:
            r1.addWidget(self._taskbar_sep_ref)
            r1.addWidget(self._taskbar_view_label)
            r1.addWidget(self.cb_calib_view)
            r1.addStretch(1)
            r2.addWidget(self.btn_run)
            r2.addWidget(self.btn_pause)
            r2.addWidget(self.btn_stop_run)
            r2.addWidget(self._taskbar_sep_view)
            r2.addWidget(self.btn_undo)
            r2.addWidget(self.btn_redo)
            r2.addStretch(1)
            self._taskbar_row2_host.show()
        else:
            r1.addWidget(self._taskbar_sep_ref)
            r1.addWidget(self._taskbar_view_label)
            r1.addWidget(self.cb_calib_view)
            r1.addWidget(self._taskbar_sep_view)
            r1.addWidget(self.btn_run)
            r1.addWidget(self.btn_pause)
            r1.addWidget(self.btn_stop_run)
            r1.addWidget(self.btn_undo)
            r1.addWidget(self.btn_redo)
            r1.addStretch(1)
            self._taskbar_row2_host.hide()
        target = r2 if compact else r1
        target.addWidget(self.btn_sync)
        target.addWidget(self.btn_more)
        self._taskbar_compact = compact

    def _apply_taskbar_compact(self) -> None:
        if not hasattr(self, "_taskbar_single_min"):
            return
        compact = self.width() < self._taskbar_single_min + 8
        if compact != self._taskbar_compact:
            self._layout_taskbar(compact)

    def resizeEvent(self, event) -> None:             # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._apply_taskbar_compact()

    def _build_context_strip(self) -> QWidget:
        """只读上下文条：分辨率 / 试跑配方 / 自动同步与保存状态。"""
        bar = QFrame()
        bar.setObjectName("StudioContextBar")
        bar.setFixedHeight(28)
        h = QHBoxLayout(bar)
        h.setContentsMargins(10, 0, 10, 0)
        h.setSpacing(8)

        self.lbl_video = QLabel("参考帧未加载")
        self.lbl_video.setProperty("role", "dim")
        h.addWidget(self.lbl_video)
        dot = QLabel("·")
        dot.setProperty("role", "dim")
        h.addWidget(dot)
        self.lbl_run_mode = QLabel("试跑：生产配方（未加载）")
        self.lbl_run_mode.setProperty("role", "dim")
        h.addWidget(self.lbl_run_mode)
        h.addStretch(1)

        self.chk_auto_sync = QCheckBox("自动同步")
        self.chk_auto_sync.setChecked(False)
        self.chk_auto_sync.setToolTip(
            "勾选后，框改动会自动写入标定；检测运行中不会自动重启，"
            "只提示待同步，需要手动确认。")
        h.addWidget(self.chk_auto_sync)
        self.lbl_status = ElidedLabel("自动保存已开启")
        self.lbl_status.setProperty("role", "dim")
        self.lbl_status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        h.addWidget(self.lbl_status)
        help_btn = QToolButton()
        help_btn.setObjectName("StudioHelp")
        help_btn.setText("?")
        help_btn.setToolTip("操作说明")
        help_btn.clicked.connect(self._show_editing_help)
        h.addWidget(help_btn)
        return bar

    def _build_canvas_tools(self) -> None:
        """画布右上角的浮动工具：图层、顶面四点、适应窗口、缩放比例。"""
        box = QFrame(self.canvas)
        box.setObjectName("CanvasTools")
        h = QHBoxLayout(box)
        h.setContentsMargins(4, 2, 4, 2)
        h.setSpacing(2)

        self.btn_layers = QToolButton()
        self.btn_layers.setText("图层 ▾")
        self.btn_layers.setPopupMode(QToolButton.InstantPopup)
        self.btn_layers.setToolTip("画布显示图层")
        layer_menu = QMenu(self.btn_layers)
        self.act_show_work = QAction("显示识别范围 / 排除区", self)
        self.act_show_work.setCheckable(True)
        self.act_show_work.toggled.connect(self._on_display_changed)
        self.act_show_labels = QAction("试跑时显示区域标签", self)
        self.act_show_labels.setCheckable(True)
        self.act_show_labels.toggled.connect(self._on_display_changed)
        self.act_show_legend = QAction("显示图例", self)
        self.act_show_legend.setCheckable(True)
        self.act_show_legend.setChecked(True)
        self.act_show_legend.toggled.connect(self._on_legend_toggled)
        layer_menu.addActions([self.act_show_work, self.act_show_labels,
                               self.act_show_legend])
        self.btn_layers.setMenu(layer_menu)
        h.addWidget(self.btn_layers)

        self.btn_plane = QToolButton()
        self.btn_plane.setText("顶面四点")
        self.btn_plane.setCheckable(True)
        self.btn_plane.setToolTip("依次点左上→右上→右下→左下，画工件顶面")
        self.btn_plane.toggled.connect(self._on_plane_toggled)
        h.addWidget(self.btn_plane)

        self.btn_fit = QToolButton()
        self.btn_fit.setText("适应窗口")
        self.btn_fit.clicked.connect(self.canvas_fit)
        h.addWidget(self.btn_fit)
        self.lbl_zoom = QLabel("100%")
        self.lbl_zoom.setProperty("role", "dim")
        self.lbl_zoom.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_zoom.setFixedWidth(38)
        h.addWidget(self.lbl_zoom)

        self.canvas_tools = box
        box.adjustSize()
        self._place_canvas_tools()
        box.show()

    def _place_canvas_tools(self) -> None:
        box = getattr(self, "canvas_tools", None)
        if box is None:
            return
        box.adjustSize()
        x = max(8, self.canvas.width() - box.width() - 10)
        box.move(x, 10)
        box.raise_()

    def eventFilter(self, obj, event):                # noqa: N802 - Qt 命名
        if obj is self.canvas and event.type() == QEvent.Resize:
            self._place_canvas_tools()
        tree = getattr(self, "tree", None)
        if tree is not None and obj is tree and event.type() == QEvent.Resize:
            QTimer.singleShot(0, self._fit_region_columns)
        return super().eventFilter(obj, event)

    def _show_editing_help(self) -> None:
        QMessageBox.information(
            self, "操作说明",
            "拖框体=移动，拖手柄=缩放，空白拖=新建，点黄色虚线=选中作业区。\n"
            "Ctrl/Alt+拖=画作业区/排除区；滚轮缩放；中键平移；双击=放大。\n\n"
            "改框后自动保存到 studio.json；要让生产检测用上新框，"
            "点「同步标定」。")

    def _run_preflight(self) -> None:
        fn = getattr(self.main, "run_preflight", None)
        if callable(fn):
            fn()
        else:
            self._status("独立模式：没有主程序可检查")

    def _build_region_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(5)

        row = QHBoxLayout()
        row.setSpacing(4)
        self.btn_delete = QPushButton("删除")
        self.btn_delete.setProperty("role", "tool")
        self.btn_delete.setToolTip("删除选中区域（Delete）")
        self.btn_delete.clicked.connect(self._delete_selected)
        row.addWidget(self.btn_delete)
        self.btn_zoom = QPushButton("放大")
        self.btn_zoom.setProperty("role", "tool")
        self.btn_zoom.setToolTip("放大选中区域（也可双击表格行）")
        self.btn_zoom.clicked.connect(self._zoom_selected)
        row.addWidget(self.btn_zoom)
        self.btn_work = QPushButton("选中作业区")
        self.btn_work.setProperty("role", "tool")
        self.btn_work.clicked.connect(self._select_work_area)
        row.addWidget(self.btn_work)
        row.addStretch(1)
        v.addLayout(row)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(6)
        self.tree.setHeaderLabels(["名称", "组", "X", "Y", "宽", "高"])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QTreeWidget.SingleSelection)
        header = self.tree.header()
        header.setMinimumSectionSize(28)
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.Interactive)
        for i in range(1, 6):
            header.setSectionResizeMode(i, QHeaderView.Fixed)
        self.tree.setColumnWidth(1, 44)
        for i in range(2, 6):
            self.tree.setColumnWidth(i, 44)
        self.tree.itemSelectionChanged.connect(self._on_tree_selection)
        self.tree.itemDoubleClicked.connect(lambda *_: self._zoom_selected())
        self.tree.installEventFilter(self)
        v.addWidget(self.tree, 1)
        QTimer.singleShot(0, self._fit_region_columns)
        return w

    def _build_group_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(5)
        self.group_list = QListWidget()
        self.group_list.setToolTip(
            "勾选=画面显示该组。生产检测的检测方式/参数在「配方」页修改；"
            "「高级实验台」里的积木参数只用于沙盒实验。")
        self.group_list.itemSelectionChanged.connect(self._on_group_selection)
        self.group_list.itemChanged.connect(self._on_group_item_changed)
        v.addWidget(self.group_list, 1)
        self.lbl_group = QLabel("")
        self.lbl_group.setWordWrap(True)
        self.lbl_group.setProperty("role", "dim")
        v.addWidget(self.lbl_group)
        return w

    # ================================================================ 绑定画布
    def _bind_canvas(self) -> None:
        c = self.canvas
        c.selectionChanged.connect(self._on_canvas_selection)
        c.objectSelected.connect(self._on_object_selected)
        c.editCommitted.connect(self._on_edit_committed)
        c.regionCreated.connect(self._on_region_created)
        c.workAreaEdited.connect(self._on_work_area_edited)
        c.workAreaChanged.connect(self._on_work_area_changed)
        c.statusMessage.connect(self._status)
        c.pauseRequested.connect(lambda: self._pause_run(True))
        c.refreshRequested.connect(self._refresh_worker)
        c.undoRequested.connect(self._undo)
        c.redoRequested.connect(self._redo)
        c.deleteRequested.connect(self._delete_region)
        c.planePointAdded.connect(self._on_plane_point)
        c.viewChanged.connect(self._on_view_changed)

        for seq, slot in (("Ctrl+S", self._save), ("Ctrl+Shift+Z", self._redo)):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)

    def _on_view_changed(self, scale: float) -> None:
        self.lbl_zoom.setText(f"{scale * 100:.0f}%")

    # ================================================================ 参考帧
    def _reload_reference(self) -> None:
        self.cfg.reference_time = float(self.spin_ref.value())
        self._load_reference()
        if self._reference_bgr is None:
            return
        self._mark_dirty()
        if self.chk_auto_sync.isChecked():
            self._sync_timer.start(1200)

    def _load_reference(self) -> None:
        image_path = str(getattr(self.cfg, "reference_image", "") or "")
        if image_path and Path(image_path).is_file():
            try:
                buf = np.fromfile(image_path, dtype=np.uint8)
                frame = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
            except (OSError, ValueError):
                frame = None
            if frame is None:
                self._reference_bgr = None
                self.canvas.set_reference_frame(None)
                self.lbl_video.setText("未加载 · 图片打不开")
                self._status(f"打不开参考帧图片：{image_path}")
                return
            self._reference_bgr = frame
            self.canvas.set_reference_frame(frame)
            self.lbl_video.setText(f"{frame.shape[1]}×{frame.shape[0]}")
            self._update_source_button()
            return
        path = self._video_path()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self._reference_bgr = None
            self.canvas.set_reference_frame(None)
            self.lbl_video.setText("未加载 · 视频打不开")
            self._status(f"打不开视频：{path}")
            return
        cap.set(cv2.CAP_PROP_POS_MSEC, float(self.cfg.reference_time) * 1000.0)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            self._reference_bgr = None
            self.canvas.set_reference_frame(None)
            self.lbl_video.setText("未加载 · 读取失败")
            self._status("取帧失败：读不到该时刻的画面")
            return
        self._reference_bgr = frame
        self.canvas.set_reference_frame(frame)
        self.lbl_video.setText(f"{frame.shape[1]}×{frame.shape[0]}")
        self._update_source_button()
        self.spin_ref.blockSignals(True)
        self.spin_ref.setValue(float(self.cfg.reference_time))
        self.spin_ref.blockSignals(False)

    def _update_source_button(self) -> None:
        if not hasattr(self, "btn_source"):
            return
        image = str(getattr(self.cfg, "reference_image", "") or "")
        path = image or self._video_path()
        name = Path(path).name or "未选择"
        # 按钮宽度固定，长文件名按实际字体宽度省略，避免把文字挤到相邻控件上。
        fm = self.btn_source.fontMetrics()
        prefix, suffix = "参考源：", "  ▾"
        budget = max(40, 205 - 22 - fm.horizontalAdvance(prefix)
                     - fm.horizontalAdvance(suffix))
        shown = fm.elidedText(name, Qt.ElideMiddle, budget)
        self.btn_source.setText(f"{prefix}{shown}{suffix}")
        self.btn_source.setToolTip(path)

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择配置台视频", str(self.workspace),
            "视频 (*.mp4 *.avi *.mov *.mkv);;全部 (*.*)")
        if not path:
            return
        self.cfg.reference_image = ""
        try:
            rel = os.path.relpath(path, str(self.workspace))
            self.cfg.video = rel if not rel.startswith("..") else path
        except ValueError:
            self.cfg.video = path
        self._load_reference()
        if self._reference_bgr is None:
            return
        self._mark_dirty()
        if self.chk_auto_sync.isChecked():
            self._sync_timer.start(1200)

    def _choose_reference_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择参考帧图片", str(self.workspace),
            "图片 (*.png *.jpg *.jpeg *.bmp);;全部 (*.*)")
        if not path:
            return
        try:
            rel = os.path.relpath(path, str(self.workspace))
            self.cfg.reference_image = rel if not rel.startswith("..") else path
        except ValueError:
            self.cfg.reference_image = path
        self._load_reference()
        if self._reference_bgr is None:
            return
        self._mark_dirty()
        if self.chk_auto_sync.isChecked():
            self._sync_timer.start(1200)

    # ================================================================ 刷新
    def _refresh_all(self) -> None:
        if self._group is None and self.cfg.groups:
            self._group = next(iter(self.cfg.groups.values()))
        self.canvas.set_config(self.cfg)
        self.canvas.set_edit_locked(bool((self.cfg.vision.anchor or {}).get("enabled")))
        self.canvas.set_current_group(self._group.id if self._group else None)
        self._refresh_region_tree()
        self._refresh_groups()
        self._refresh_display()
        self.canvas.update()

    def _refresh_region_tree(self) -> None:
        self.tree.blockSignals(True)
        self.tree.clear()
        self._rows = {}
        for r in self.cfg.regions:
            g = self.cfg.groups.get(r.group)
            x, y, w, h = r.bbox()
            gname = g.name if g else r.group
            item = QTreeWidgetItem([_short_region_name(r.name, gname), gname,
                                    f"{x:.0f}", f"{y:.0f}", f"{w:.0f}", f"{h:.0f}"])
            item.setData(0, Qt.UserRole, r.id)
            item.setToolTip(0, f"{r.id} · {r.name}")
            item.setTextAlignment(1, Qt.AlignCenter)
            for col in range(2, 6):
                item.setTextAlignment(col, Qt.AlignRight | Qt.AlignVCenter)
            self.tree.addTopLevelItem(item)
            self._rows[r.id] = item
        self.tree.blockSignals(False)
        self.tabs.setTabText(0, f"区域 {len(self.cfg.regions)}")
        QTimer.singleShot(0, self._fit_region_columns)
        if self._selected is not None and self._selected.id in self._rows:
            self._selecting = True
            self.tree.setCurrentItem(self._rows[self._selected.id])
            self._selecting = False

    def _refresh_groups(self) -> None:
        self.group_list.blockSignals(True)
        self.group_list.clear()
        for g in self.cfg.groups.values():
            cls = BLOCKS.get(g.block)
            item = QListWidgetItem(f"{g.name}  [{cls.name if cls else g.block}]")
            item.setData(Qt.UserRole, g.id)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if g.visible else Qt.Unchecked)
            self.group_list.addItem(item)
        self.group_list.blockSignals(False)
        if self._group is not None and self._group.id in self.cfg.groups:
            self._select_group(self._group.id)

    def _refresh_display(self) -> None:
        for act, value in ((self.act_show_work, self.cfg.vision.show_work_area),
                           (self.act_show_labels, self.cfg.vision.show_labels)):
            act.blockSignals(True)
            act.setChecked(bool(value))
            act.blockSignals(False)
        self.canvas.show_legend = self.act_show_legend.isChecked()
        self.canvas.update()

    def _fit_region_columns(self) -> None:
        """名称列吃掉剩余宽度，避免“焊环 第1…”被截断。"""
        if not hasattr(self, "tree"):
            return
        fixed = sum(self.tree.columnWidth(i) for i in range(1, 6))
        width = max(96, self.tree.viewport().width() - fixed - 4)
        self.tree.setColumnWidth(0, width)

    def showEvent(self, event) -> None:               # noqa: N802 - Qt 命名
        super().showEvent(event)
        QTimer.singleShot(0, self._fit_region_columns)

    def _update_row(self, region: Region) -> None:
        item = getattr(self, "_rows", {}).get(region.id)
        if item is None:
            return
        g = self.cfg.groups.get(region.group)
        x, y, w, h = region.bbox()
        item.setText(0, _short_region_name(region.name, g.name if g else region.group))
        item.setText(1, g.name if g else region.group)
        item.setText(2, f"{x:.0f}")
        item.setText(3, f"{y:.0f}")
        item.setText(4, f"{w:.0f}")
        item.setText(5, f"{h:.0f}")

    # ================================================================ 选择
    def _on_tree_selection(self) -> None:
        if self._selecting:
            return
        items = self.tree.selectedItems()
        if not items:
            return
        r = self._find_region(items[0].data(0, Qt.UserRole))
        if r is not None:
            self._select_region(r, from_tree=True)

    def _on_canvas_selection(self, region) -> None:
        self._select_region(region, from_canvas=True)

    def _on_object_selected(self, kind: str) -> None:
        if kind == "work":
            self._selected = None
            self._selecting = True
            self.tree.clearSelection()
            self._selecting = False
            self._status("已选中作业区：拖框体/8 个白手柄变形；右键空白取消选中后可继续选检测框")
        elif kind == "region" and self._selected is not None:
            self._status(f"已选中 {self._selected.name}")
        elif not kind:
            self._status("未选中")

    def _select_region(self, region: Region | None, from_tree=False, from_canvas=False) -> None:
        self._selected = region
        if not from_canvas:
            self.canvas.set_selected(region, emit=False)
        if not from_tree:
            self._selecting = True
            item = getattr(self, "_rows", {}).get(region.id) if region else None
            if item is not None:
                self.tree.setCurrentItem(item)
            else:
                self.tree.clearSelection()
            self._selecting = False
        if region is not None:
            self._select_group(region.group)
            self.canvas.set_current_group(region.group)
        if self.worker is not None:
            self.worker.set_skip(region.id if region else None)

    def _select_group(self, gid: str) -> None:
        g = self.cfg.groups.get(gid)
        if g is None:
            return
        self._group = g
        self.canvas.set_current_group(g.id)
        idx = list(self.cfg.groups.keys()).index(gid)
        if 0 <= idx < self.group_list.count():
            self.group_list.blockSignals(True)
            self.group_list.setCurrentRow(idx)
            self.group_list.blockSignals(False)
        cls = BLOCKS.get(g.block)
        self.lbl_group.setText(f"{g.name} · {cls.name if cls else g.block}")
        self.lbl_group.setToolTip("检测方式/参数在「配方」页或高级实验台修改")

    def _on_group_selection(self) -> None:
        item = self.group_list.currentItem()
        if item is None:
            return
        g = self.cfg.groups.get(item.data(Qt.UserRole))
        if g is not None:
            self._group = g
            self.canvas.set_current_group(g.id)
            cls = BLOCKS.get(g.block)
            self.lbl_group.setText(f"{g.name} · {cls.name if cls else g.block}")
            self.lbl_group.setToolTip("检测方式/参数在「配方」页或高级实验台修改")

    def _on_group_item_changed(self, item: QListWidgetItem) -> None:
        gid = item.data(Qt.UserRole)
        g = self.cfg.groups.get(gid)
        if g is None:
            return
        g.visible = item.checkState() == Qt.Checked
        self.canvas.update()
        self._refresh_worker()
        self._mark_dirty(sync=False)

    # ================================================================ 编辑
    def _push_history(self, entry: dict) -> None:
        self._history.append(entry)
        if len(self._history) > 100:
            self._history.pop(0)
        self._redo_stack.clear()

    def _on_edit_committed(self, region: Region, old: list, new: list) -> None:
        if old == new:
            return
        self._push_history({"kind": "region", "id": region.id,
                            "group": region.group, "old": old, "new": new})
        self._update_row(region)
        if self.worker is not None:
            self.worker.reset_group(region.group)
        self._mark_dirty()
        x0, y0, x1, y1 = region.bbox()
        self._status(f"已更新 {region.name}（{x1 - x0:.0f} x {y1 - y0:.0f}）")

    def _on_work_area_edited(self, old: list, new: list) -> None:
        if old == new:
            return
        self._push_history({"kind": "work", "old": old, "new": new})
        x0, y0, x1, y1 = bbox(new)
        self._status(f"作业区已更新（{x1 - x0:.0f} x {y1 - y0:.0f}）；"
                     "只保存到 studio.json，主程序识别不使用作业区")
        # 作业区是配置台的全局约束，不在 calib 里，所以只保存、不同步标定
        self._mark_dirty(sync=False)
        self.canvas.update()

    def _select_work_area(self) -> None:
        self.canvas.select_work_area()

    def _on_region_created(self, region: Region) -> None:
        self._push_history({"kind": "create", "region": region.to_dict()})
        self._refresh_region_tree()
        self._select_region(region, from_canvas=True)
        if self.worker is not None:
            self.worker.rebuild()
        self._mark_dirty()
        self._status(f"已新增 {region.name}（同步只覆盖标定里已有的组/焊环）")

    def _on_work_area_changed(self) -> None:
        self._mark_dirty(sync=False)
        self._status("排除区已更新（只影响配置台试跑）")

    def _undo(self) -> None:
        if not self._history:
            self._status("没有可撤销的操作")
            return
        entry = self._history.pop()
        if entry["kind"] == "plane":
            self.cfg.vision.board_quad = [
                [float(x), float(y)] for x, y in entry["old"]]
            self._redo_stack.append(entry)
            self._mark_dirty(sync=False)
            self.canvas.update()
            self._status("已撤销工件顶面修改")
            return
        if entry["kind"] == "create":
            rid = str(entry["region"].get("id") or "")
            removed = self.cfg.remove_regions([rid])
            if not removed:
                self._status("区域已不存在，无法撤销")
                return
            if self._selected is not None and self._selected.id == rid:
                self._selected = None
                self.canvas.set_selected(None, emit=False)
            self._redo_stack.append(entry)
            self._refresh_region_tree()
            if self.worker is not None:
                self.worker.rebuild()
            self._mark_dirty()
            self._status("已撤销：新增区域")
            return
        if entry["kind"] == "delete":
            r = self._restore_region(entry["region"])
            self._redo_stack.append(entry)
            self._refresh_region_tree()
            if self.worker is not None:
                self.worker.rebuild()
            if r is not None:
                self._select_region(r)
            self._mark_dirty()
            self._status(f"已撤销删除：{r.name if r else ''}")
            return
        if entry["kind"] == "work":
            self.cfg.vision.work_area = [[float(x), float(y)] for x, y in entry["old"]]
            self._redo_stack.append(entry)
            self._mark_dirty(sync=False)
            self.canvas.update()
            self._status("已撤销作业区修改")
            return
        r = self._find_region(entry["id"])
        if r is None:
            self._status("区域已不存在，无法撤销")
            return
        r.points = [[float(x), float(y)] for x, y in entry["old"]]
        self._redo_stack.append(entry)
        if self.worker is not None:
            self.worker.reset_group(r.group)
        self._update_row(r)
        self._select_region(r)
        self._mark_dirty()
        self._status(f"已撤销：{r.name}")

    def _redo(self) -> None:
        if not self._redo_stack:
            self._status("没有可重做的操作")
            return
        entry = self._redo_stack.pop()
        if entry["kind"] == "plane":
            self.cfg.vision.board_quad = [
                [float(x), float(y)] for x, y in entry["new"]]
            self._history.append(entry)
            self._mark_dirty(sync=False)
            self.canvas.update()
            self._status("已重做工件顶面修改")
            return
        if entry["kind"] == "create":
            r = self._restore_region(entry["region"])
            self._history.append(entry)
            self._refresh_region_tree()
            if self.worker is not None:
                self.worker.rebuild()
            if r is not None:
                self._select_region(r)
            self._mark_dirty()
            self._status(f"已重做新增：{r.name if r else ''}")
            return
        if entry["kind"] == "delete":
            rid = str(entry["region"].get("id") or "")
            removed = self.cfg.remove_regions([rid])
            if not removed:
                self._status("区域已不存在，无法重做")
                return
            if self._selected is not None and self._selected.id == rid:
                self._selected = None
                self.canvas.set_selected(None, emit=False)
            self._history.append(entry)
            self._refresh_region_tree()
            if self.worker is not None:
                self.worker.rebuild()
            self._mark_dirty()
            self._status("已重做：删除区域")
            return
        if entry["kind"] == "work":
            self.cfg.vision.work_area = [[float(x), float(y)] for x, y in entry["new"]]
            self._history.append(entry)
            self._mark_dirty(sync=False)
            self.canvas.update()
            self._status("已重做作业区修改")
            return
        r = self._find_region(entry["id"])
        if r is None:
            self._status("区域已不存在，无法重做")
            return
        r.points = [[float(x), float(y)] for x, y in entry["new"]]
        self._history.append(entry)
        if self.worker is not None:
            self.worker.reset_group(r.group)
        self._update_row(r)
        self._select_region(r)
        self._mark_dirty()
        self._status(f"已重做：{r.name}")

    def _delete_selected(self) -> None:
        if self._selected is not None:
            self._delete_region(self._selected)

    def _delete_region(self, region: Region) -> None:
        if region is None:
            return
        ans = QMessageBox.question(
            self, "删除区域",
            f"删除「{region.name}」？\n\n注意：主程序标定里已有的检测区域不会自动删除，"
            "同步时会报告“未找到对应区域”。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        snapshot = region.to_dict()
        removed = self.cfg.remove_regions([region.id])
        if removed:
            self._push_history({"kind": "delete", "region": snapshot})
        if self._selected is region:
            self._selected = None
            self.canvas.set_selected(None, emit=False)
        self._refresh_region_tree()
        if self.worker is not None:
            self.worker.rebuild()
        self._mark_dirty()
        self._status(f"已删除 {region.name}")

    def _zoom_selected(self) -> None:
        if self._selected is not None or self.canvas.selected_kind == "work":
            self.canvas.zoom_to_selected()

    # ================================================================ 顶面四点
    def _on_plane_toggled(self, checked: bool) -> None:
        self._plane_pts = []
        self.canvas.set_plane_mode(bool(checked))
        if checked:
            self._status("工件顶面：依次点 左上 → 右上 → 右下 → 左下")

    def _on_plane_point(self, pt) -> None:
        self._plane_pts.append([float(pt[0]), float(pt[1])])
        n = len(self._plane_pts)
        if n < 4:
            self._status(f"工件顶面：已点 {n}/4（左上→右上→右下→左下）")
            return
        old = [list(p) for p in (self.cfg.vision.board_quad or [])]
        new = [list(p) for p in self._plane_pts]
        if old != new:
            self._push_history({"kind": "plane", "old": old, "new": new})
        self.cfg.vision.board_quad = new
        self._plane_pts = []
        self.btn_plane.blockSignals(True)
        self.btn_plane.setChecked(False)
        self.btn_plane.blockSignals(False)
        self.canvas.set_plane_mode(False)
        # 平面一变，试跑运行时里的单应就过期了，必须停掉重建
        if self.worker is not None:
            self._stop_run()
            self._status("工件顶面已更新；试跑已停止，点『试跑』按新平面重建")
        else:
            self._status("工件顶面已更新")
        self._mark_dirty()
        if self.chk_auto_sync.isChecked():
            self._sync_timer.start(800)

    # ================================================================ 显示
    def _on_display_changed(self, *_args) -> None:
        v = self.cfg.vision
        v.show_work_area = self.act_show_work.isChecked()
        v.show_labels = self.act_show_labels.isChecked()
        self.canvas.update()
        self._refresh_worker()
        self._mark_dirty(sync=False)

    def _on_legend_toggled(self, checked: bool) -> None:
        self.canvas.show_legend = bool(checked)
        self.canvas.update()

    # ================================================================ 保存/同步
    def _mark_dirty(self, sync: bool = True) -> None:
        if sync and getattr(self, "cb_calib_view", None) is not None:
            if not self._geometry_view:
                self._geometry_view = str(self.cb_calib_view.currentData() or "")
                self._geometry_ref = str(self.cfg.reference_image or "")
        self._dirty = True
        self._autosave_timer.start(600)
        if sync and self.chk_auto_sync.isChecked():
            self._sync_timer.start(1200)

    def _save(self) -> None:
        self._autosave_timer.stop()
        try:
            self.cfg.save(str(self.studio_path))
            self._dirty = False
            self._loaded_mtime = self._studio_mtime()
            self._save_note = f"已自动保存 {time.strftime('%H:%M:%S')}"
            if not self._status_timer.isActive():
                self.lbl_status.setText(self._save_note)
            self._status(f"已保存 {self.studio_path.name}")
        except Exception as exc:                       # noqa: BLE001
            log_exception("SCOPE_App", type(exc), exc, exc.__traceback__)
            self._status(f"保存失败：{exc}")

    def _reload_config(self) -> None:
        """重新读 studio.json（独立配置台改完后用）。"""
        if self._dirty:
            ans = QMessageBox.question(
                self, "重新载入",
                "当前有未保存的框改动，重新载入会丢弃它们。继续？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
        self._stop_run()
        try:
            cfg = StudioConfig.load(str(self.studio_path))
        except Exception as exc:                       # noqa: BLE001
            log_exception("SCOPE_App", type(exc), exc, exc.__traceback__)
            self._status(f"载入失败：{exc}")
            return
        self.cfg = cfg
        self._selected = None
        self._group = None
        self._history.clear()
        self._redo_stack.clear()
        self._plane_pts = []
        self._dirty = False
        self._geometry_view = ""
        if self.btn_plane.isChecked():
            self.btn_plane.setChecked(False)
        else:
            self.canvas.set_plane_mode(False)
        self._loaded_mtime = self._studio_mtime()
        self._load_reference()
        self._refresh_all()
        self._geometry_view = str(self.cb_calib_view.currentData() or "")
        self._geometry_ref = str(self.cfg.reference_image or "")
        self._status(f"已重新载入 {self.studio_path.name}")

    def _check_studio_file(self) -> None:
        """独立配置台保存后自动载入；本页有未保存改动时不覆盖。"""
        if self._syncing:
            return
        mtime = self._studio_mtime()
        if mtime <= 0 or abs(mtime - self._loaded_mtime) < 1e-6:
            return
        if self._dirty:
            self._status("studio.json 已被外部修改；当前有未保存改动，未自动载入")
            return
        self._reload_config()

    def _sync_to_calib(self, manual: bool = False) -> None:
        self._sync_timer.stop()
        if self._syncing:
            return
        main = self.main
        if main is None:
            self._status("独立模式：没有主程序标定可同步")
            return
        station = getattr(main, "station", None)
        recipe = getattr(main, "recipe", None)
        calib = getattr(main, "calib", None)
        if station is None or calib is None:
            self._status("主程序尚未加载工位/标定，无法同步")
            if manual:
                QMessageBox.warning(self, "同步到标定", "主程序尚未加载工位或标定。")
            return
        was_running = getattr(main, "engine", None) is not None
        camera_id = str(self.cb_calib_view.currentData() or "")
        target = calib.view(camera_id) if camera_id else calib.primary_view()
        src_ref = str(self._geometry_ref or self.cfg.reference_image or "")
        dst_ref = (str(getattr(target, "reference_image", "") or "")
                   if target is not None else "")
        cross_view = bool(self._geometry_view and camera_id
                          and camera_id != self._geometry_view)
        if (cross_view and src_ref and dst_ref
                and not same_reference(src_ref, dst_ref)):
            msg = ("拒绝同步：当前区域集是在另一个视角的参考帧上画的。\n\n"
                   f"编辑时视角：{self._geometry_view}\n"
                   f"编辑时参考帧：{src_ref}\n"
                   f"目标视角 {camera_id}：{dst_ref}\n\n"
                   "继续会把其他相机的框写进本视角。请先重新载入/重画。")
            self._status("未同步：参考帧属于其他视角")
            if manual:
                QMessageBox.warning(self, "同步到标定", msg)
            return
        if cross_view:
            if not manual:
                if not self._pending_sync:
                    self._pending_sync = True
                    self.btn_sync.setText("同步标定 *")
                self._status(
                    f"框是在视角 {self._geometry_view} 下编辑的；"
                    f"未自动同步到 {camera_id}，请手动确认")
                return
            reply = QMessageBox.question(
                self, "同步到标定",
                f"当前区域集是在视角 {self._geometry_view} 下编辑的，"
                f"仍要写入视角 {camera_id} 吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply != QMessageBox.Yes:
                self._status("已取消同步；标定未改动")
                return
        if was_running and not manual:
            # 自动同步绝不替你重启产线：只挂起，等操作员手动确认
            if not self._pending_sync:
                self._pending_sync = True
                self.btn_sync.setText("同步标定 *")
                self._status("检测运行中：框改动待同步，点「同步标定」确认应用")
            return
        if manual:
            lines = [
                f"目标：工位 {station.id} / 标定 {calib.id} / 视角 {camera_id}",
                f"参考帧：{Path(src_ref).name if src_ref else '无'}",
                f"区域：{len(self.cfg.regions)} 个",
            ]
            if was_running:
                lines.append("检测正在运行；同步会停止并重启，当前件会中断。")
            text = "\n".join(lines) + "\n\n继续写入标定？"
            if QMessageBox.question(
                    self, "同步到标定", text,
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No) != QMessageBox.Yes:
                self._status("已取消同步；标定未改动")
                return
        self._syncing = True
        try:
            report = apply_studio_sync(
                self.cfg, calib, self.store,
                frame_size=self.canvas.ref_size,
                camera_id=camera_id,
                require_reference_match=not cross_view)
            if not report.ok():
                detail = "\n".join([f"• {w}" for w in report.warnings]
                                   + [f"• {s}" for s in report.skipped])
                if report.warnings:
                    msg = "未写入标定：\n" + detail
                    self._status("未同步：" + report.warnings[0])
                elif report.skipped:
                    msg = "没有可写回的框：\n" + detail
                    self._status("没有可写回的框（详见同步对话框）")
                else:
                    msg = ("标定已是最新，无需写入。"
                           "（吸尘区/接触证据等分组不参与主程序标定同步）")
                    self._status("标定已是最新（吸尘/接触等分组不参与同步）")
                if manual:
                    QMessageBox.information(self, "同步到标定", msg)
                return
            # 先更新热重载基准，再让主程序重载；否则热重载定时器会再停一次检测
            self.store.mark_clean()
            main.apply_config(station.id, recipe.id if recipe is not None else None,
                              start=was_running)
            self.store.mark_clean()
            self._pending_sync = False
            self.btn_sync.setText("同步标定")
            msg = f"已同步到标定 {calib.id}：{report.summary()}"
            self._status(msg)
            detail = "\n".join([f"• {w}" for w in report.warnings]
                               + [f"• {s}" for s in report.skipped])
            if detail:
                self.lbl_status.setToolTip(detail)
            if manual:
                QMessageBox.information(self, "同步到标定",
                                        msg + ("\n\n" + detail if detail else ""))
        except Exception as exc:                       # noqa: BLE001
            log_exception("SCOPE_App", type(exc), exc, exc.__traceback__)
            self._status(f"同步失败：{exc}")
            if manual:
                QMessageBox.critical(self, "同步失败", str(exc))
        finally:
            self._syncing = False

    # ================================================================ 试跑
    def _start_run(self) -> None:
        if self.worker is not None:
            self._stop_run()
        # 主监控线程可能还在收尾：它占着视频源/相机，且 QThread 尚未退出时
        # 直接开试跑会触发 Qt 的线程销毁 abort（闪退）。
        main = self.main
        if main is not None and getattr(main, "engine", None) is not None:
            QMessageBox.warning(
                self, "试跑",
                "主监控检测还在运行或收尾。请先停止检测，等状态灯回到空闲后再试跑。")
            return
        if self._reference_bgr is not None:
            self.canvas.set_reference_frame(self._reference_bgr)
        else:
            self._status("参考帧未加载，检测区域编辑不可用；生产试跑仍可运行")

        station = getattr(main, "station", None)
        recipe = getattr(main, "recipe", None)
        calib = getattr(main, "calib", None)
        if station is None or recipe is None or calib is None:
            QMessageBox.warning(
                self, "生产配方试跑",
                "需要主程序先加载工位/配方/标定；独立配置台没有生产配方上下文。")
            return
        try:
            from ..services.engine import EnginePipeline
            # 生产配方是唯一真相：监控和试跑用同一个已应用版本。盘上版本不一致时
            # （例如外部编辑还没触发热重载）先让主程序重载，避免两页跑两代配方。
            station, recipe, calib, note = self._reload_if_stale(
                main, station, recipe, calib)
            eng = EnginePipeline(station, recipe, calib)
        except BaseException as exc:               # 视频打不开 / SystemExit
            QMessageBox.critical(self, "生产配方试跑", f"无法启动生产引擎：{exc}")
            return
        self.worker = ProductionRunWorker(eng)
        self.worker.failed.connect(self._on_run_failed)
        self.worker.finishedRun.connect(self._on_run_finished)
        self.worker.start()
        self._poll_timer.start(33)
        self.canvas.begin_tryrun()
        self.btn_run.setEnabled(False)
        self.btn_run.setText("试跑中")
        self.btn_pause.setText("暂停")
        self.btn_pause.setEnabled(True)
        self.btn_stop_run.setEnabled(True)
        self._status(f"生产配方试跑：{station.name} / {recipe.name}"
                     f"{self._revision_text(recipe)} / {calib.id}"
                     "（参数、顺序、门控与监控同一份）" + note)

    # ------------------------------------------------------------ 生产配方
    @staticmethod
    def _revision_text(recipe) -> str:
        rev = getattr(recipe, "revision", None)
        return f" r{rev}" if rev is not None else ""

    def refresh_production_badge(self) -> None:
        """“试跑”栏标出正在生产的那份配方；配置台不单独选配方。"""
        if not hasattr(self, "lbl_run_mode"):
            return
        recipe = getattr(self.main, "recipe", None) if self.main is not None else None
        if recipe is None:
            self.lbl_run_mode.setText("试跑：生产配方（未加载）")
            return
        self.lbl_run_mode.setText(
            f"试跑：生产配方 {recipe.id}{self._revision_text(recipe)}（跟随顶栏）")

    def _reload_if_stale(self, main, station, recipe, calib):
        """盘上的配方与运行中的不是同一版时，先让主程序重载再试跑。"""
        try:
            disk = self.store.load_recipe(recipe.id)
        except Exception as exc:                   # noqa: BLE001
            return station, recipe, calib, f"（读取磁盘配方失败：{exc}）"
        rev = getattr(recipe, "revision", None)
        disk_rev = getattr(disk, "revision", None)
        if disk is None or rev is None or disk_rev is None or int(disk_rev) == int(rev):
            return station, recipe, calib, ""
        main.apply_config(station.id, recipe.id, start=False)
        return (getattr(main, "station", None) or station,
                getattr(main, "recipe", None) or recipe,
                getattr(main, "calib", None) or calib,
                f"（磁盘 r{disk_rev} 比主程序 r{rev} 新，已先重新载入生产配置）")

    def _pause_run(self, value: bool = True) -> None:
        if self.worker is None:
            return
        self.worker.paused = bool(value)
        self.canvas.set_paused(bool(value))
        self.btn_pause.setText("继续" if value else "暂停")
        self._status("试跑已暂停（可直接拖框；松手后点继续）" if value else "试跑继续")

    def _stop_run(self) -> None:
        self._poll_timer.stop()
        w = self.worker
        self.worker = None
        if w is not None:
            for sig in ("finishedRun", "failed"):
                try:
                    getattr(w, sig).disconnect()
                except Exception:
                    pass
            try:
                w.stop()
                if w.wait(3000):
                    w.deleteLater()
                else:
                    # 还在 StudioRuntime 初始化里；让它跑完自己销毁，别删运行中的 QThread
                    w.finished.connect(w.deleteLater)
                    self._zombies.append(w)
            except Exception:
                pass
        self.canvas.clear_tryrun()
        if self._reference_bgr is not None:
            self.canvas.set_reference_frame(self._reference_bgr)
        self.btn_run.setEnabled(True)
        self.btn_run.setText("试跑")
        self.btn_pause.setText("暂停")
        self.btn_pause.setEnabled(False)
        self.btn_stop_run.setEnabled(False)
        self._status("已停止试跑，回到参考帧")

    def _poll_worker(self) -> None:
        if self.worker is None:
            return
        snap = self.worker.slot.take()
        if snap:
            self.canvas.set_tryrun_snapshot(**snap)
            self.canvas.set_paused(self.worker.paused)

    def _refresh_worker(self) -> None:
        if self.worker is not None:
            self.worker.request_refresh()

    def _on_run_failed(self, msg: str) -> None:
        self._status(msg)
        QMessageBox.warning(self, "试跑", msg)
        QTimer.singleShot(0, self._stop_run)

    def _on_run_finished(self) -> None:
        self._poll_timer.stop()
        w = self.worker
        self.worker = None
        if w is not None:
            try:
                w.wait(1000)
            except Exception:
                pass
        self._status("试跑结束；画面停在最后一帧，点『停止』回参考帧")
        self.btn_pause.setEnabled(False)

    # ================================================================ 其他
    def canvas_fit(self) -> None:
        self.canvas.fit_view()

    def start_trial(self) -> None:
        """主窗口 F5 在配置台页调用。"""
        self._start_run()

    def stop_trial(self) -> None:
        """主窗口 F6 在配置台页调用。"""
        self._stop_run()

    def choose_video(self) -> None:
        """主窗口 F7 在配置台页调用。"""
        self._choose_video()

    def _open_full_studio(self) -> None:
        exes = [self.workspace / "SCOPE_Studio" / "dist" / "SCOPE_Studio.exe",
                self.workspace / "SCOPE_Studio" / "SCOPE_Studio.exe",
                self.workspace / "SCOPE_Studio.exe"]
        exe = next((p for p in exes if p.exists()), None)
        script = self.workspace / "SCOPE_Studio" / "studio_main.py"
        if getattr(sys, "frozen", False) and exe is not None:
            cmd = [str(exe)]
        elif script.exists():
            cmd = [sys.executable, str(script)]
        else:
            QMessageBox.information(self, "完整配置台",
                                    "找不到 SCOPE_Studio。请先运行 python SCOPE_Studio/studio_main.py，"
                                    "或构建 SCOPE_Studio.exe。")
            return
        try:
            subprocess.Popen(cmd, cwd=str(self.workspace))
            self._status("已打开独立配置台（检测区域/积木实验；检测参数要在主程序「配方」页改，"
                         "框可同步到标定后才用于生产）")
        except Exception as exc:                       # noqa: BLE001
            QMessageBox.critical(self, "打开完整配置台", str(exc))

    def _status(self, text: str) -> None:
        self.lbl_status.setText(text)
        self.lbl_status.setToolTip(text)
        self._status_timer.start(5000)

    def _restore_status(self) -> None:
        self.lbl_status.setText(self._save_note)
        self.lbl_status.setToolTip("")

    def shutdown(self) -> None:
        """由主窗口关闭时调用：落盘未保存的框，停掉试跑线程/定时器。"""
        self._file_timer.stop()
        self._sync_timer.stop()
        self._autosave_timer.stop()
        if self._dirty:
            self._save()
        self._stop_run()

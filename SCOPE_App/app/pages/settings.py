"""系统设置：只暴露真正会生效的项，并标注生效时机。"""
from __future__ import annotations

import copy
import os
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                               QDoubleSpinBox, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QMessageBox, QPlainTextEdit, QPushButton,
                               QScrollArea, QSizePolicy, QSpinBox,
                               QStackedWidget, QToolButton,
                               QVBoxLayout, QWidget)

from scope.config.schema import (calibration_from_dict, read_json,
                                 recipe_from_dict, station_from_dict, write_json)

from .. import theme
from ..services.events import EventBus
from ..services.records import RecordStore
from ..widgets.common import MetricStrip
from .base import PageBase

VIEW_OPTIONS = [("raw", "原帧+叠加"), ("stable", "矫正视图"), ("both", "双视图")]
OVERLAYS = [("zones", "工件平面/长边/角位"), ("rings", "焊环"),
            ("labels", "数值标签"), ("panel", "信息面板"), ("heat", "热力图")]
START_PAGES = [("live", "监控"), ("recipe", "配方"), ("calib", "配置台"),
               ("station", "工位"), ("records", "追溯"), ("diag", "诊断"),
               ("settings", "设置"), ("logs", "日志")]


class _EditableIdentityCombo(QComboBox):
    """大号可编辑下拉：候选来自主数据，也兼容旧的手输姓名。"""

    def __init__(self, placeholder: str, parent=None) -> None:
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.NoInsert)
        self.setFixedHeight(44)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setPlaceholderText(placeholder)
        if self.lineEdit() is not None:
            self.lineEdit().setPlaceholderText(placeholder)

    def text(self) -> str:                     # 兼容旧的 QLineEdit 接口
        return self.currentText().strip()

    def setText(self, value: str) -> None:     # 兼容旧的 QLineEdit 接口
        text = str(value or "").strip()
        if not text:
            self.setCurrentIndex(-1)
            self.setEditText("")
            return
        self.setCurrentText(text)


def _field_widget(label: str, widget: QWidget, hint: str = "") -> QWidget:
    host = QWidget()
    host.setObjectName("SettingsField")
    box = QVBoxLayout(host)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(6)
    name = QLabel(label)
    name.setObjectName("SettingsFieldLabel")
    box.addWidget(name)
    box.addWidget(widget, 1)
    if hint:
        note = QLabel(hint)
        note.setObjectName("SettingsFieldHint")
        note.setWordWrap(True)
        box.addWidget(note)
    return host


def _fields_grid(fields, columns: int = 2) -> QWidget:
    host = QWidget()
    host.setObjectName("SettingsRow")
    grid = QGridLayout(host)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(14)
    for index, field in enumerate(fields):
        label, widget = field[0], field[1]
        hint = field[2] if len(field) > 2 else ""
        grid.addWidget(_field_widget(label, widget, hint),
                       index // columns, index % columns)
    for col in range(columns):
        grid.setColumnStretch(col, 1)
    return host


def _toggle_grid(boxes, columns: int = 2) -> QWidget:
    host = QWidget()
    host.setObjectName("SettingsRow")
    grid = QGridLayout(host)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(10)
    for index, box in enumerate(boxes):
        grid.addWidget(box, index // columns, index % columns)
    for col in range(columns):
        grid.setColumnStretch(col, 1)
    return host


def _page_desc(text: str) -> QLabel:
    """兼容旧调用：页级说明不再常驻，只保留为隐藏的无障碍文本。"""
    label = QLabel(text)
    label.setObjectName("SettingsTabDesc")
    label.setWordWrap(True)
    label.hide()
    return label


def _dim_note(text: str) -> QLabel:
    """说明默认收起，避免每张卡下面都挂一段文字；需要时看 tooltip。"""
    label = QLabel(text)
    label.setObjectName("SettingsFieldHint")
    label.setWordWrap(True)
    label.setToolTip(text)
    label.hide()
    return label


class _SettingsSection(QFrame):
    """设置页分区：只有标题和内容，不再有副标题/边框卡片。"""

    def __init__(self, title: str, hint: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("SettingsSection")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 14)
        root.setSpacing(10)
        title_label = QLabel(title)
        title_label.setObjectName("SettingsSectionTitle")
        if hint:
            title_label.setToolTip(hint)
        root.addWidget(title_label)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(10)
        root.addLayout(self.body)

    def add(self, widget: QWidget) -> QWidget:
        self.body.addWidget(widget)
        return widget


def _field_widget(label: str, widget: QWidget, hint: str = "") -> QWidget:
    """主字段标签在上；短字段标签在左、控件固定宽度，降低页面高度。"""
    host = QWidget()
    host.setObjectName("SettingsField")
    wide = (isinstance(widget, (_EditableIdentityCombo, QLineEdit, QPlainTextEdit))
            or (widget.layout() is not None and widget.layout().count() > 1)
            or (isinstance(widget, QLabel)
                and widget.property("role") in ("mono", "dim", "bodySm")))
    if wide:
        box = QVBoxLayout(host)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(5)
        if label:
            name = QLabel(label)
            name.setObjectName("SettingsFieldLabel")
            box.addWidget(name)
        box.addWidget(widget, 1)
        if hint:
            name.setToolTip(hint)
            widget.setToolTip(hint)
        return host
    row = QHBoxLayout(host)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(12)
    if label:
        name = QLabel(label)
        name.setObjectName("SettingsFieldLabel")
        name.setMinimumWidth(130)
        name.setMaximumWidth(180)
        row.addWidget(name, 0)
    widget.setMinimumWidth(190)
    widget.setMaximumWidth(320)
    row.addWidget(widget, 0)
    row.addStretch(1)
    if hint:
        name.setToolTip(hint)
        widget.setToolTip(hint)
    return host


def _fields_grid(fields, columns: int = 2) -> QWidget:
    host = QWidget()
    host.setObjectName("SettingsRow")
    grid = QGridLayout(host)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(24)
    grid.setVerticalSpacing(8)
    for index, field in enumerate(fields):
        label, widget = field[0], field[1]
        hint = field[2] if len(field) > 2 else ""
        grid.addWidget(_field_widget(label, widget, hint),
                       index // columns, index % columns)
    for col in range(columns):
        grid.setColumnStretch(col, 1)
    return host


def _toggle_grid(boxes, columns: int = 2) -> QWidget:
    host = QWidget()
    host.setObjectName("SettingsRow")
    grid = QGridLayout(host)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(24)
    grid.setVerticalSpacing(6)
    for index, box in enumerate(boxes):
        grid.addWidget(box, index // columns, index % columns)
    for col in range(columns):
        grid.setColumnStretch(col, 1)
    return host


_SettingsCard = _SettingsSection


class SettingsPage(PageBase):
    """app.json 的图形编辑器。"""

    settingsChanged = Signal(dict)
    configRestored = Signal()
    captureEmptyRequested = Signal()
    captureFlowRequested = Signal()
    simplifiedRequested = Signal()

    def __init__(self, store, records: RecordStore, events: EventBus,
                 stop_engine=None, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("SettingsPage")
        self.store = store
        self.records = records
        self.events = events
        self.stop_engine = stop_engine or (lambda: None)
        self._loading = False
        self._dirty = False
        self._cfg = copy.deepcopy(self.store.load_app())
        self._roster = self.store.load_roster()
        self._build_ui()
        self._load_form(self._cfg)

    # ------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 12)
        root.setSpacing(10)
        bar = QHBoxLayout()
        title = QLabel("设置")
        title.setObjectName("SettingsPageTitle")
        bar.addWidget(title)
        bar.addStretch(1)
        root.addLayout(bar)

        shell = QHBoxLayout()
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(12)
        self.nav = QListWidget()
        self.nav.setObjectName("SettingsNav")
        self.nav.setFixedWidth(168)
        self.nav.setFocusPolicy(Qt.NoFocus)
        self.stack = QStackedWidget()
        for label, builder in (
                ("通用", self._build_general),
                ("运行", self._build_run),
                ("分件", self._build_cycle),
                ("记录与告警", self._build_alarm),
                ("存储与录像", self._build_storage),
                ("通信集成", self._build_integration)):
            self.nav.addItem(label)
            self.stack.addWidget(self._scroll(builder()))
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)
        shell.addWidget(self.nav)
        shell.addWidget(self.stack, 1)
        root.addLayout(shell, 1)

        footer = QWidget()
        footer.setObjectName("SettingsFooter")
        fh = QHBoxLayout(footer)
        fh.setContentsMargins(0, 0, 0, 0)
        fh.setSpacing(8)
        self.lb_dirty = QLabel("")
        self.lb_dirty.setObjectName("SettingsDirty")
        self.lb_dirty.hide()
        fh.addWidget(self.lb_dirty)
        fh.addStretch(1)
        self.btn_cancel = QPushButton("取消修改")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_edits)
        self.btn_defaults = QPushButton("恢复默认")
        self.btn_defaults.clicked.connect(self._restore_defaults)
        self.btn_save = QPushButton("保存设置")
        self.btn_save.setProperty("role", "primary")
        self.btn_save.clicked.connect(self.save)
        fh.addWidget(self.btn_cancel)
        fh.addWidget(self.btn_defaults)
        fh.addWidget(self.btn_save)
        root.addWidget(footer)
        self.status = QLabel("")
        self.status.hide()

    @staticmethod
    def _scroll(body: QWidget) -> QWidget:
        body.setObjectName("SettingsPanel")
        layout = body.layout()
        if layout is not None:
            layout.setContentsMargins(18, 16, 18, 16)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(body)
        return scroll

    def _sync_dirty_ui(self) -> None:
        dirty = bool(self._dirty)
        if hasattr(self, "lb_dirty"):
            self.lb_dirty.setVisible(dirty)
            self.lb_dirty.setText("● 未保存修改" if dirty else "")
        if hasattr(self, "btn_cancel"):
            self.btn_cancel.setEnabled(dirty)

    def _cancel_edits(self) -> None:
        if not self._dirty:
            return
        if QMessageBox.question(
                self, "取消修改",
                "放弃未保存的修改，恢复为已保存的配置？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No) != QMessageBox.Yes:
            return
        self.revert_pending()

    def _build_general(self) -> QWidget:
        body = QWidget()
        body.setObjectName("SettingsBody")
        root = QVBoxLayout(body)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        root.addWidget(_page_desc("界面、启动页与配置行为"))

        card = _SettingsCard("界面", "语言、主题、默认启动页和精简值守入口")
        self.cb_language = QComboBox()
        self.cb_language.addItem("简体中文", "zh-CN")
        self.cb_language.setEnabled(False)
        self.cb_theme = QComboBox()
        self.cb_theme.addItem("浅色（工程台）", "light")
        self.cb_theme.setEnabled(False)
        self.btn_simplified = QPushButton("进入精简值守模式")
        self.btn_simplified.setProperty("role", "primary")
        self.btn_simplified.setMaximumWidth(300)
        self.btn_simplified.clicked.connect(self.simplifiedRequested.emit)
        self.cb_start_page = QComboBox()
        for key, label in START_PAGES:
            self.cb_start_page.addItem(label, key)
        card.add(_fields_grid([
            ("语言", self.cb_language, "暂固定简体中文"),
            ("主题", self.cb_theme, "当前固定浅色 E 方案"),
        ], 2))
        card.add(_field_widget("默认启动页", self.cb_start_page,
                               "下次进入程序时打开该页"))
        card.add(_field_widget("界面模式", self.btn_simplified,
                               "只显示视频、工步和报警；退出在精简页右上角"))
        root.addWidget(card)

        behavior = _SettingsCard("配置行为", "配置文件变化后的处理方式")
        self.ck_hot_reload = QCheckBox("配置文件变化后自动重载（推荐）")
        behavior.add(_toggle_grid([self.ck_hot_reload], 1))
        behavior.add(_dim_note("语言/主题暂不开放切换；其余项保存后立即生效或按标注执行。"))
        root.addWidget(behavior)
        root.addStretch(1)

        self.ck_hot_reload.toggled.connect(self._mark_dirty)
        self.cb_start_page.currentIndexChanged.connect(self._mark_dirty)
        return body

    def _build_run(self) -> QWidget:
        body = QWidget()
        body.setObjectName("SettingsBody")
        root = QVBoxLayout(body)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        root.addWidget(_page_desc("启动默认工位/配方、自动检测与默认画面"))

        card = _SettingsCard("启动默认", "以下项在下次启动程序时生效")
        self.cb_default_station = QComboBox()
        self.cb_default_recipe = QComboBox()
        self.ck_auto_start = QCheckBox("启动程序后自动开始检测")
        card.add(_fields_grid([
            ("默认工位", self.cb_default_station, "下次启动生效"),
            ("默认配方", self.cb_default_recipe, "下次启动生效"),
        ], 2))
        card.add(_toggle_grid([self.ck_auto_start], 1))
        card.add(_dim_note(
            "自动检测打开后无人值守启动即开始；日常操作建议保持关闭。\n"
            "彩色/黑白识别模式在「工位 → 相机 → 识别模式」中按工位设置；"
            "黑白为实验模式，含颜色专用工步的配方会提示复核。"))
        root.addWidget(card)

        view_card = _SettingsCard("画面", "进入监控页时的默认视图与叠加项")
        self.cb_view = QComboBox()
        for key, label in VIEW_OPTIONS:
            self.cb_view.addItem(label, key)
        self.overlay_boxes: dict[str, QCheckBox] = {}
        boxes = []
        for key, label in OVERLAYS:
            box = QCheckBox(label)
            box.toggled.connect(self._mark_dirty)
            self.overlay_boxes[key] = box
            boxes.append(box)
        view_card.add(_fields_grid([
            ("默认视图", self.cb_view, "只影响监控页显示"),
        ], 1))
        view_card.add(_field_widget(
            "默认叠加项", _toggle_grid(boxes, 3), "全部只影响显示，不改判定"))
        root.addWidget(view_card)
        root.addStretch(1)

        for widget in (self.cb_default_station, self.cb_default_recipe,
                       self.cb_view):
            widget.currentIndexChanged.connect(self._mark_dirty)
        self.ck_auto_start.toggled.connect(self._mark_dirty)
        return body

    def _build_cycle(self) -> QWidget:
        body = QWidget()
        body.setObjectName("SettingsBody")
        root = QVBoxLayout(body)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        root.addWidget(_page_desc("人工 / HTTP / 空场 / 流向四种分件方式"))

        mode_card = _SettingsCard("分件方式", "决定一轮工件何时开始、何时收尾")
        self.cb_cycle_mode = QComboBox()
        self.cb_cycle_mode.addItem("人工分件（结束本件/下一件）", "manual")
        self.cb_cycle_mode.addItem("HTTP 外触发（PLC/边缘盒）", "http")
        self.cb_cycle_mode.addItem("空场自动识别", "auto_empty")
        self.cb_cycle_mode.addItem("流向分件（方向 + 到位防呆）", "flow")
        self.sp_pre_roll = QDoubleSpinBox()
        self.sp_pre_roll.setRange(0.0, 30.0)
        self.sp_pre_roll.setSingleStep(0.5)
        self.sp_pre_roll.setDecimals(1)
        self.sp_pre_roll.setSuffix(" s")
        self.ck_auto_next = QCheckBox("本件完成后自动收尾并等待下一件")
        mode_card.add(_field_widget("", self.cb_cycle_mode))
        mode_card.add(_fields_grid([
            ("预录", self.sp_pre_roll, "开始触发前 N 秒画面补进录像开头"),
        ], 1))
        mode_card.add(_toggle_grid([self.ck_auto_next], 1))
        root.addWidget(mode_card)

        http_card = _SettingsCard("HTTP 触发", "PLC / 边缘盒通过 HTTP 开始或结束本件")
        self.ed_http_host = QLineEdit("127.0.0.1")
        self.sp_http_port = QSpinBox()
        self.sp_http_port.setRange(1, 65535)
        self.sp_http_port.setValue(8765)
        self.ed_http_token = QLineEdit()
        self.ed_http_token.setPlaceholderText("可留空；车间网络建议设置")
        http_card.add(_fields_grid([
            ("监听地址", self.ed_http_host),
            ("端口", self.sp_http_port),
        ], 2))
        http_card.add(_field_widget("Token", self.ed_http_token,
                                    "非空时请求带 X-Scope-Token 头"))
        http_card.add(_dim_note(
            "端点：POST /cycle/start、POST /cycle/end，GET /status 查询状态。"
            "服务随「开始检测」启动，停止检测时关闭。"))
        self._http_section = http_card
        root.addWidget(http_card)

        empty_card = _SettingsCard("空场自动识别", "按矫正视图与空场基准的差异自动分件")
        self.sp_empty_diff = QDoubleSpinBox()
        self.sp_empty_diff.setRange(0.1, 255.0)
        self.sp_empty_diff.setSingleStep(0.5)
        self.sp_empty_diff.setDecimals(1)
        self.sp_present_frames = QSpinBox()
        self.sp_present_frames.setRange(1, 300)
        self.sp_present_frames.setSuffix(" 帧")
        self.sp_absent_frames = QSpinBox()
        self.sp_absent_frames.setRange(1, 600)
        self.sp_absent_frames.setSuffix(" 帧")
        self.lb_empty_ref = QLabel("未设置")
        self.lb_empty_ref.setWordWrap(True)
        self.lb_empty_ref.setProperty("role", "mono")
        self.btn_capture_empty = QPushButton("采集当前空场基准")
        self.btn_capture_empty.setMaximumWidth(300)
        self.btn_capture_empty.clicked.connect(
            lambda: self.captureEmptyRequested.emit())
        empty_card.add(_fields_grid([
            ("差异阈值", self.sp_empty_diff, "矫正视图与空场基准的平均绝对差"),
            ("确认有件", self.sp_present_frames),
            ("确认空场", self.sp_absent_frames),
        ], 3))
        empty_card.add(_field_widget("基准图", self.lb_empty_ref,
                                     "采集前请先开始检测，并确保工位上没有工件"))
        empty_card.add(self.btn_capture_empty)
        empty_card.add(_dim_note("改完点「保存设置」，下次开始检测生效。"))
        self._empty_section = empty_card
        root.addWidget(empty_card)

        flow_card = _SettingsCard("流向分件", "方向 + 到位防呆；产品未完整进入不建件")
        self.cb_flow_dir = QComboBox()
        for key, label in (("ltr", "左→右"), ("rtl", "右→左"),
                           ("ttb", "上→下"), ("btt", "下→上"),
                           ("none", "不校验方向")):
            self.cb_flow_dir.addItem(label, key)
        self.cb_flow_check = QComboBox()
        self.cb_flow_check.addItem("严格：不符不建件 + 报警", "strict")
        self.cb_flow_check.addItem("仅报警，仍按到位建件", "warn")
        self.cb_flow_check.addItem("关闭方向校验", "off")
        self.cb_flow_arrive = QComboBox()
        self.cb_flow_arrive.addItem("完全进入检测窗即建件", "inside")
        self.cb_flow_arrive.addItem("静止稳定后建件", "settle")
        self.sp_flow_hold = QDoubleSpinBox()
        self.sp_flow_hold.setRange(0.0, 10.0)
        self.sp_flow_hold.setSingleStep(0.5)
        self.sp_flow_hold.setDecimals(1)
        self.sp_flow_hold.setSuffix(" s")
        self.sp_flow_angle = QSpinBox()
        self.sp_flow_angle.setRange(5, 90)
        self.sp_flow_angle.setSuffix(" °")
        self.sp_flow_travel = QSpinBox()
        self.sp_flow_travel.setRange(0, 2000)
        self.sp_flow_travel.setSuffix(" px")
        self.sp_flow_area = QDoubleSpinBox()
        self.sp_flow_area.setRange(0.01, 1.0)
        self.sp_flow_area.setSingleStep(0.01)
        self.sp_flow_area.setDecimals(2)
        self.sp_flow_pad = QSpinBox()
        self.sp_flow_pad.setRange(0, 100)
        self.sp_flow_pad.setSuffix(" %")
        self.sp_flow_arrive_timeout = QSpinBox()
        self.sp_flow_arrive_timeout.setRange(0, 3600)
        self.sp_flow_arrive_timeout.setSuffix(" s")
        self.sp_flow_arrive_timeout.setSpecialValueText("不报警")
        self.sp_flow_exit_timeout = QSpinBox()
        self.sp_flow_exit_timeout.setRange(0, 3600)
        self.sp_flow_exit_timeout.setSuffix(" s")
        self.sp_flow_exit_timeout.setSpecialValueText("不报警")
        self.lb_flow_ref = QLabel("未设置")
        self.lb_flow_ref.setWordWrap(True)
        self.lb_flow_ref.setProperty("role", "mono")
        self.lb_flow_window = QLabel("自动（按标定工件平面外扩）")
        self.lb_flow_window.setWordWrap(True)
        self.lb_flow_window.setProperty("role", "dim")
        self.btn_capture_flow = QPushButton("采集流向空场基准")
        self.btn_capture_flow.clicked.connect(
            lambda: self.captureFlowRequested.emit())
        self.btn_flow_window = QPushButton("恢复自动检测窗")
        self.btn_flow_window.clicked.connect(self._restore_flow_window)
        flow_card.add(_fields_grid([
            ("来料方向", self.cb_flow_dir),
            ("方向防呆", self.cb_flow_check),
            ("到位方式", self.cb_flow_arrive),
        ], 2))
        flow_card.add(_fields_grid([
            ("静止时间", self.sp_flow_hold, "仅“静止稳定后建件”生效"),
            ("方向容差", self.sp_flow_angle, "位移与配置方向的最大夹角"),
            ("最小位移", self.sp_flow_travel, "不足则记“方向未知”，不硬判错"),
            ("到位面积", self.sp_flow_area, "前景面积 / 检测窗面积"),
            ("检测窗外扩", self.sp_flow_pad),
            ("到位超时", self.sp_flow_arrive_timeout,
             "有件但一直不到位，只报警不放行"),
            ("离开超时", self.sp_flow_exit_timeout,
             "本件已收尾但一直不消失"),
        ], 2))
        flow_card.add(_field_widget("检测窗", self.lb_flow_window,
                                    "采集基准后固定；「恢复自动检测窗」可重来"))
        flow_card.add(_field_widget("基准图", self.lb_flow_ref))
        flow_btns = QWidget()
        flow_btns.setObjectName("SettingsRow")
        hf = QHBoxLayout(flow_btns)
        hf.setContentsMargins(0, 0, 0, 0)
        hf.setSpacing(8)
        hf.addWidget(self.btn_capture_flow)
        hf.addWidget(self.btn_flow_window)
        hf.addStretch(1)
        flow_card.add(flow_btns)
        flow_card.add(_dim_note(
            "产品未完整进入/方向不符/上一件未离开时不会建件；"
            "提前离开记「未完成」，不会记 OK。"))
        self._flow_section = flow_card
        root.addWidget(flow_card)
        root.addStretch(1)

        for widget in (self.sp_pre_roll, self.sp_empty_diff,
                       self.sp_present_frames, self.sp_absent_frames,
                       self.sp_http_port, self.sp_flow_hold,
                       self.sp_flow_angle, self.sp_flow_travel,
                       self.sp_flow_area, self.sp_flow_pad,
                       self.sp_flow_arrive_timeout, self.sp_flow_exit_timeout):
            widget.valueChanged.connect(self._mark_dirty)
        for widget in (self.ed_http_host, self.ed_http_token):
            widget.textChanged.connect(self._mark_dirty)
        self.sp_flow_pad.valueChanged.connect(self._update_flow_window_label)
        for combo in (self.cb_cycle_mode, self.cb_flow_dir,
                      self.cb_flow_check, self.cb_flow_arrive):
            combo.currentIndexChanged.connect(self._mark_dirty)
        self.cb_cycle_mode.currentIndexChanged.connect(
            self._update_cycle_sections)
        self.ck_auto_next.toggled.connect(self._mark_dirty)
        self._update_cycle_sections()
        return body

    def _update_cycle_sections(self, *_args) -> None:
        mode = str(self.cb_cycle_mode.currentData() or "manual")
        self._http_section.setVisible(mode == "http")
        self._empty_section.setVisible(mode == "auto_empty")
        self._flow_section.setVisible(mode == "flow")

    def _build_alarm(self) -> QWidget:
        body = QWidget()
        body.setObjectName("SettingsBody")
        root = QVBoxLayout(body)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        root.addWidget(_page_desc(
            "当班身份与主数据、记录保留、工步确认帧、报警与录像"))

        identity = _SettingsCard(
            "身份与主数据", "当班身份写入每轮记录；主数据供人工确认弹窗点选")
        self.ed_operator = _EditableIdentityCombo("选择或输入操作员")
        self.ed_shift = _EditableIdentityCombo("选择或输入班次")
        identity.add(_fields_grid([
            ("当班操作员", self.ed_operator,
             "开件时锁定；匹配主数据时同时写入 operator_id"),
            ("当班班次", self.ed_shift,
             "开件时锁定；匹配主数据时同时写入 shift_id"),
        ], 2))
        roster_row = QWidget()
        roster_row.setObjectName("SettingsRow")
        hr = QHBoxLayout(roster_row)
        hr.setContentsMargins(0, 0, 0, 0)
        hr.setSpacing(10)
        self.lb_roster = QLabel("")
        self.lb_roster.setProperty("role", "dim")
        self.lb_roster.setToolTip(
            "人工确认弹窗只显示启用项；没有操作员时给「未指定」")
        self.btn_roster = QPushButton("编辑人员/班次/原因…")
        self.btn_roster.setProperty("role", "tool")
        self.btn_roster.setToolTip("主数据保存在 config/roster.json")
        self.btn_roster.clicked.connect(self._edit_roster)
        hr.addWidget(self.lb_roster)
        hr.addStretch(1)
        hr.addWidget(self.btn_roster)
        identity.add(roster_row)
        root.addWidget(identity)

        retention = _SettingsCard("记录保留", "按结果分保留期；0 表示不自动清理")
        self.sp_retention = QSpinBox()
        self.sp_retention.setRange(0, 3650)
        self.sp_retention.setSuffix(" 天")
        self.sp_retention.setSpecialValueText("不自动清理")
        self.sp_retention_ng = QSpinBox()
        self.sp_retention_ng.setRange(0, 3650)
        self.sp_retention_ng.setSuffix(" 天")
        self.sp_retention_ng.setSpecialValueText("不自动清理")
        self.sp_max_total_gb = QDoubleSpinBox()
        self.sp_max_total_gb.setRange(0.0, 100000.0)
        self.sp_max_total_gb.setSingleStep(10.0)
        self.sp_max_total_gb.setDecimals(1)
        self.sp_max_total_gb.setSuffix(" GB")
        self.sp_max_total_gb.setSpecialValueText("不限制")
        retention.add(_fields_grid([
            ("OK 保留", self.sp_retention, "按结果分保留期"),
            ("NG 保留", self.sp_retention_ng, "NG/中断/未完成/试跑"),
        ], 2))
        retention.add(_field_widget(
            "记录目录上限", self.sp_max_total_gb,
            "含录像/详情/信号；超出从最旧 OK 清理"))
        root.addWidget(retention)

        thumbs = _SettingsCard(
            "工步确认帧", "每工步首次判定时留一张小图；默认关闭，不参与判定")
        self.ck_thumbs = QCheckBox("保存确认帧")
        self.sp_thumb_px = QSpinBox()
        self.sp_thumb_px.setRange(80, 480)
        self.sp_thumb_px.setSingleStep(20)
        self.sp_thumb_px.setSuffix(" px")
        self.ck_thumb_ng_full = QCheckBox("NG 保存整帧")
        thumbs.add(_toggle_grid([self.ck_thumbs], 1))
        self._thumb_options = QWidget()
        self._thumb_options.setObjectName("SettingsRow")
        tov = QVBoxLayout(self._thumb_options)
        tov.setContentsMargins(0, 0, 0, 0)
        tov.setSpacing(8)
        tov.addWidget(_fields_grid([
            ("长边", self.sp_thumb_px, "只影响追溯页显示"),
        ], 1))
        tov.addWidget(_toggle_grid([self.ck_thumb_ng_full], 1))
        thumbs.add(self._thumb_options)
        self.ck_thumbs.toggled.connect(self._thumb_options.setVisible)
        self._thumb_options.setVisible(self.ck_thumbs.isChecked())
        root.addWidget(thumbs)

        alarms = _SettingsCard("报警", "报警类型、提示方式与冷却/持续提醒")
        self.ck_alarm_cycle = QCheckBox("节拍超时")
        self.ck_alarm_step = QCheckBox("工步超时 / 延后完成 NG")
        self.ck_alarm_track = QCheckBox("跟踪丢失")
        self.ck_alarm_clip = QCheckBox("录像失败/截断")
        self.ck_alarm_disk = QCheckBox("磁盘/配额")
        self.sp_toast = QSpinBox()
        self.sp_toast.setRange(0, 60)
        self.sp_toast.setSuffix(" s")
        self.sp_toast.setSpecialValueText("不弹浮层")
        self.ck_sound = QCheckBox("报警时响铃")
        self.sp_alarm_cooldown = QDoubleSpinBox()
        self.sp_alarm_cooldown.setRange(0.0, 60.0)
        self.sp_alarm_cooldown.setSingleStep(0.5)
        self.sp_alarm_cooldown.setDecimals(1)
        self.sp_alarm_cooldown.setSuffix(" s")
        self.sp_alarm_cooldown.setSpecialValueText("不合并")
        self.sp_repeat_notice = QSpinBox()
        self.sp_repeat_notice.setRange(0, 600)
        self.sp_repeat_notice.setSuffix(" s")
        self.sp_repeat_notice.setSpecialValueText("不再提醒")
        self.ck_critical_bypass = QCheckBox("critical 始终提示")
        alarms.add(_field_widget(
            "触发类型", _toggle_grid(
                [self.ck_alarm_cycle, self.ck_alarm_step, self.ck_alarm_track,
                 self.ck_alarm_clip, self.ck_alarm_disk], 2)))
        alarms.add(_field_widget(
            "提示方式", _toggle_grid([self.ck_sound], 2)))
        alarms.add(_field_widget(
            "浮层时长", self.sp_toast, "0 = 不弹浮层"))
        self._alarm_advanced = QWidget()
        self._alarm_advanced.setObjectName("SettingsRow")
        aov = QVBoxLayout(self._alarm_advanced)
        aov.setContentsMargins(0, 0, 0, 0)
        aov.setSpacing(10)
        aov.addWidget(_fields_grid([
            ("报警冷却", self.sp_alarm_cooldown,
             "同类报警在该窗口内只提示一次；0=关闭"),
            ("持续提醒", self.sp_repeat_notice,
             "条件持续存在时，每隔这么久再提示一次"),
        ], 2))
        aov.addWidget(_toggle_grid([self.ck_critical_bypass], 2))
        alarms.add(self._alarm_advanced)
        self._alarm_advanced.hide()
        adv_btn = QToolButton()
        adv_btn.setObjectName("SettingsAdvanced")
        adv_btn.setText("高级 ▸")
        adv_btn.setCheckable(True)
        adv_btn.toggled.connect(self._alarm_advanced.setVisible)
        adv_btn.toggled.connect(
            lambda on: adv_btn.setText("高级 ▾" if on else "高级 ▸"))
        alarms.add(adv_btn)
        root.addWidget(alarms)

        root.addStretch(1)

        for widget in (self.ed_operator, self.ed_shift):
            if isinstance(widget, _EditableIdentityCombo):
                widget.editTextChanged.connect(self._mark_dirty)
            else:
                widget.textChanged.connect(self._mark_dirty)
        for widget in (self.sp_retention, self.sp_retention_ng, self.sp_toast,
                       self.sp_thumb_px, self.sp_alarm_cooldown,
                       self.sp_repeat_notice, self.sp_max_total_gb):
            widget.valueChanged.connect(self._mark_dirty)
        for box in (self.ck_alarm_cycle, self.ck_alarm_step, self.ck_alarm_track,
                    self.ck_alarm_clip, self.ck_alarm_disk,
                    self.ck_sound, self.ck_thumbs, self.ck_thumb_ng_full,
                    self.ck_critical_bypass):
            box.toggled.connect(self._mark_dirty)
        return body

    def _build_storage(self) -> QWidget:
        body = QWidget()
        body.setObjectName("SettingsBody")
        root = QVBoxLayout(body)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        root.addWidget(_page_desc("目录、容量治理与配置备份"))

        dirs = _SettingsCard("目录", "记录与日志的实际落盘位置")
        self.lb_records = QLabel(str(self.records.root))
        self.lb_logs = QLabel(str(self.events.root))
        for label in (self.lb_records, self.lb_logs):
            label.setWordWrap(True)
            label.setProperty("role", "mono")
        row_open = QWidget()
        row_open.setObjectName("SettingsRow")
        h = QHBoxLayout(row_open)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        btn_rec = QPushButton("打开记录目录")
        btn_rec.clicked.connect(lambda: self._open_path(self.records.root))
        btn_log = QPushButton("打开日志目录")
        btn_log.clicked.connect(lambda: self._open_path(self.events.root))
        h.addWidget(btn_rec)
        h.addWidget(btn_log)
        h.addStretch(1)
        dirs.add(_field_widget("记录目录", self.lb_records))
        dirs.add(_field_widget("日志目录", self.lb_logs))
        dirs.add(row_open)
        root.addWidget(dirs)

        capacity = _SettingsCard(
            "容量与清理", "低于最小空闲跳过录像；超出上限从最旧 OK 清理")
        self.sp_min_free_gb = QDoubleSpinBox()
        self.sp_min_free_gb.setRange(0.0, 10000.0)
        self.sp_min_free_gb.setSingleStep(0.5)
        self.sp_min_free_gb.setDecimals(1)
        self.sp_min_free_gb.setSuffix(" GB")
        self.storage_metrics = MetricStrip(5)
        self.lb_estimate = QLabel("—")
        self.lb_estimate.setWordWrap(True)
        self.lb_estimate.setProperty("role", "bodySm")
        capacity.add(_fields_grid([
            ("录像最小空闲", self.sp_min_free_gb, "低于此值跳过录像并报警"),
        ], 1))
        capacity.add(_field_widget("当前占用", self.storage_metrics))
        capacity.add(_field_widget("容量估算", self.lb_estimate))
        row_clean = QWidget()
        row_clean.setObjectName("SettingsRow")
        hc = QHBoxLayout(row_clean)
        hc.setContentsMargins(0, 0, 0, 0)
        self.btn_cleanup = QPushButton("按保留天数清理旧记录/日志")
        self.btn_cleanup.clicked.connect(self._cleanup)
        hc.addWidget(self.btn_cleanup)
        hc.addStretch(1)
        capacity.add(row_clean)
        root.addWidget(capacity)

        backup = _SettingsCard("配置备份", "备份/恢复 config/；恢复前会先停检测")
        row_backup = QWidget()
        row_backup.setObjectName("SettingsRow")
        hb = QHBoxLayout(row_backup)
        hb.setContentsMargins(0, 0, 0, 0)
        hb.setSpacing(8)
        btn_backup = QPushButton("备份 config/")
        btn_backup.clicked.connect(self._backup_config)
        btn_restore = QPushButton("从备份恢复…")
        btn_restore.setProperty("role", "danger")
        btn_restore.clicked.connect(self._restore_config)
        hb.addWidget(btn_backup)
        hb.addWidget(btn_restore)
        hb.addStretch(1)
        backup.add(row_backup)
        self.lb_backup = QLabel("")
        self.lb_backup.setProperty("role", "dim")
        self.lb_backup.setWordWrap(True)
        self.lb_backup.hide()
        backup.add(self.lb_backup)
        backup.add(_dim_note(
            "恢复配置会先停检测，并把当前 config/ 再备份一份；"
            "只覆盖压缩包里存在的文件，不删除额外配置。"))
        root.addWidget(backup)
        output = _SettingsCard("视频输出", "全程录像用于调试，下次开始检测生效")
        self.ck_record = QCheckBox("录制带叠加的检测视频")
        self.ed_out_dir = QLineEdit("out")
        self.sp_out_scale = QDoubleSpinBox()
        self.sp_out_scale.setRange(0.25, 1.0)
        self.sp_out_scale.setSingleStep(0.05)
        self.sp_out_scale.setDecimals(2)
        output.add(_toggle_grid([self.ck_record], 1))
        output.add(_field_widget("输出目录", self.ed_out_dir))
        output.add(_fields_grid([
            ("输出缩放", self.sp_out_scale, "1.00 = 原分辨率"),
        ], 1))
        root.addWidget(output)

        clip = _SettingsCard("逐件录像", "每个视角一个 mp4；旁路写盘，不参与判定")
        self.ck_clip = QCheckBox("启用（每个视角一个 mp4）")
        self.cb_clip_policy = QComboBox()
        self.cb_clip_policy.addItem("全部", "all")
        self.cb_clip_policy.addItem("仅 NG", "ng")
        self.cb_clip_policy.addItem("抽样", "sample")
        self.sp_clip_sample = QSpinBox()
        self.sp_clip_sample.setRange(1, 10000)
        self.sp_clip_sample.setSuffix(" 件")
        self.sp_clip_scale = QDoubleSpinBox()
        self.sp_clip_scale.setRange(0.25, 1.0)
        self.sp_clip_scale.setSingleStep(0.05)
        self.sp_clip_scale.setDecimals(2)
        self.sp_clip_fps = QSpinBox()
        self.sp_clip_fps.setRange(5, 60)
        self.sp_clip_fps.setSuffix(" fps")
        self.cb_clip_codec = QComboBox()
        self.cb_clip_codec.addItem("自动（硬件优先）", "auto")
        self.cb_clip_codec.addItem("H.264（硬件优先）", "h264")
        self.cb_clip_codec.addItem("libx264（CPU）", "libx264")
        self.cb_clip_codec.addItem("mp4v（兼容）", "mp4v")
        self.sp_post_roll = QDoubleSpinBox()
        self.sp_post_roll.setRange(0.0, 30.0)
        self.sp_post_roll.setSingleStep(0.5)
        self.sp_post_roll.setDecimals(1)
        self.sp_post_roll.setSuffix(" s")
        self.sp_clip_max_mb = QSpinBox()
        self.sp_clip_max_mb.setRange(50, 20000)
        self.sp_clip_max_mb.setSuffix(" MB")
        clip.add(_toggle_grid([self.ck_clip], 1))
        self._clip_options = QWidget()
        self._clip_options.setObjectName("SettingsRow")
        cov = QVBoxLayout(self._clip_options)
        cov.setContentsMargins(0, 0, 0, 0)
        cov.setSpacing(10)
        policy_row = QWidget()
        policy_row.setObjectName("SettingsRow")
        hp = QHBoxLayout(policy_row)
        hp.setContentsMargins(0, 0, 0, 0)
        hp.setSpacing(8)
        hp.addWidget(self.cb_clip_policy)
        hp.addWidget(QLabel("每"))
        hp.addWidget(self.sp_clip_sample)
        hp.addWidget(QLabel("件"))
        hp.addStretch(1)
        cov.addWidget(_field_widget("保存策略", policy_row, "全部 / 仅 NG / 抽样"))
        quality_row = QWidget()
        quality_row.setObjectName("SettingsRow")
        hq = QHBoxLayout(quality_row)
        hq.setContentsMargins(0, 0, 0, 0)
        hq.setSpacing(8)
        hq.addWidget(QLabel("缩放"))
        hq.addWidget(self.sp_clip_scale)
        hq.addWidget(QLabel("帧率"))
        hq.addWidget(self.sp_clip_fps)
        hq.addWidget(self.cb_clip_codec)
        hq.addStretch(1)
        cov.addWidget(_field_widget("画质", quality_row, "缩放 / 帧率 / 编码"))
        tail_row = QWidget()
        tail_row.setObjectName("SettingsRow")
        ht = QHBoxLayout(tail_row)
        ht.setContentsMargins(0, 0, 0, 0)
        ht.setSpacing(8)
        ht.addWidget(QLabel("后录"))
        ht.addWidget(self.sp_post_roll)
        ht.addWidget(QLabel("单件上限"))
        ht.addWidget(self.sp_clip_max_mb)
        ht.addStretch(1)
        cov.addWidget(_field_widget("收尾", tail_row, "后录与单件大小上限"))
        clip.add(self._clip_options)
        self.ck_clip.toggled.connect(self._clip_options.setVisible)
        self._clip_options.setVisible(self.ck_clip.isChecked())
        root.addWidget(clip)

        root.addStretch(1)

        for widget in (self.sp_min_free_gb, self.sp_max_total_gb,
                       self.sp_out_scale, self.sp_clip_sample,
                       self.sp_clip_scale, self.sp_clip_fps,
                       self.sp_post_roll, self.sp_clip_max_mb):
            widget.valueChanged.connect(self._mark_dirty)
            widget.valueChanged.connect(self._update_storage_labels)
        self.ed_out_dir.textChanged.connect(self._mark_dirty)
        for box in (self.ck_record, self.ck_clip):
            box.toggled.connect(self._mark_dirty)
        for combo in (self.cb_clip_policy, self.cb_clip_codec):
            combo.currentIndexChanged.connect(self._mark_dirty)
        self.cb_clip_codec.currentIndexChanged.connect(self._update_storage_labels)
        return body

    def _build_integration(self) -> QWidget:
        body = QWidget()
        body.setObjectName("SettingsBody")
        root = QVBoxLayout(body)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        root.addWidget(_page_desc("外部系统对接预留"))
        card = _SettingsCard("外部系统对接", "本期只保留位置，不提供假开关")
        for label, text in (("MQTT", "检测结果/报警上报"),
                            ("OPC UA", "与 PLC 交互"),
                            ("PLC IO", "到位/放行硬触发"),
                            ("HTTP", "MES 结果回传")):
            card.add(_dim_note(f"{label} · {text}（未实现）"))
        card.add(_dim_note("通信集成不在本期范围内；后续接入时再补真实配置项。"))
        root.addWidget(card)
        root.addStretch(1)
        return body
    def _update_roster_summary(self) -> None:
        if not hasattr(self, "lb_roster"):
            return
        self.lb_roster.setText(
            f"人员 {len(self._roster.active_operators())} · "
            f"班次 {len(self._roster.active_shifts())} · "
            f"原因 {len(self._roster.active_reasons())}")

    def _fill_identity_choices(self) -> None:
        """刷新当班身份下拉；保留当前已输入值，不触发脏标记。"""
        if not hasattr(self, "ed_operator"):
            return
        pairs = (
            (self.ed_operator,
             [e.name for e in self._roster.active_operators()]),
            (self.ed_shift,
             [e.name for e in self._roster.active_shifts()]),
        )
        for combo, names in pairs:
            current = combo.currentText().strip()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            combo.setCurrentIndex(-1)
            combo.setEditText(current)
            combo.blockSignals(False)

    def reload_roster_external(self) -> None:
        """外部改了 roster.json：没有未保存修改时才接管。"""
        if self._dirty:
            return
        self._roster = self.store.load_roster()
        self._update_roster_summary()
        self._fill_identity_choices()

    def _edit_roster(self) -> None:
        from ..dialogs.roster import RosterDialog
        dialog = RosterDialog(self._roster, self)
        if dialog.exec() != QDialog.Accepted:
            return
        self._roster = dialog.roster()
        self._update_roster_summary()
        self._fill_identity_choices()
        self._mark_dirty()
        self.status.setText("主数据已修改 · 点「保存设置」后写入 roster.json")

    # ------------------------------------------------------------ 载入/保存
    def refresh_choices(self) -> None:
        cur_sid = self.cb_default_station.currentData()
        cur_rid = self.cb_default_recipe.currentData()
        self.cb_default_station.blockSignals(True)
        self.cb_default_recipe.blockSignals(True)
        self.cb_default_station.clear()
        self.cb_default_station.addItem("（跟随第一个工位）", "")
        for st in self.store.list_stations():
            self.cb_default_station.addItem(f"{st.id}  {st.name}", st.id)
        self.cb_default_recipe.clear()
        self.cb_default_recipe.addItem("（跟随工位绑定）", "")
        for rp in self.store.list_recipes(include_archived=False):
            self.cb_default_recipe.addItem(f"{rp.id}  {rp.name} v{rp.version}", rp.id)
        for combo, value in ((self.cb_default_station, cur_sid),
                             (self.cb_default_recipe, cur_rid)):
            idx = combo.findData(value)
            combo.setCurrentIndex(max(0, idx))
        self.cb_default_station.blockSignals(False)
        self.cb_default_recipe.blockSignals(False)

    def _load_form(self, cfg: dict) -> None:
        self._loading = True
        try:
            self.refresh_choices()
            live = cfg.get("live") or {}
            alarm = cfg.get("alarm") or {}
            rec = cfg.get("records") or {}
            out = cfg.get("output") or {}
            idx = self.cb_start_page.findData(str(live.get("start_page", "live")))
            self.cb_start_page.setCurrentIndex(max(0, idx))
            self.ck_hot_reload.setChecked(bool(cfg.get("hot_reload", True)))
            idx = self.cb_view.findData(str(live.get("view", "raw")))
            self.cb_view.setCurrentIndex(max(0, idx))
            overlay = live.get("overlay") or {}
            for key, box in self.overlay_boxes.items():
                box.setChecked(bool(overlay.get(key, True)))
            idx = self.cb_default_station.findData(str(live.get("default_station", "")))
            self.cb_default_station.setCurrentIndex(max(0, idx))
            idx = self.cb_default_recipe.findData(str(live.get("default_recipe", "")))
            self.cb_default_recipe.setCurrentIndex(max(0, idx))
            self.ck_auto_start.setChecked(bool(live.get("auto_start", False)))
            cyc = cfg.get("cycle") or {}
            idx = self.cb_cycle_mode.findData(str(cyc.get("mode", "manual")))
            self.cb_cycle_mode.setCurrentIndex(max(0, idx))
            self.sp_pre_roll.setValue(float(cyc.get("pre_roll_s", 3.0) or 0.0))
            self.ck_auto_next.setChecked(bool(cyc.get("auto_next", True)))
            self.ed_http_host.setText(str(cyc.get("http_host", "127.0.0.1") or "127.0.0.1"))
            self.sp_http_port.setValue(int(cyc.get("http_port", 8765) or 8765))
            self.ed_http_token.setText(str(cyc.get("http_token", "") or ""))
            self.sp_empty_diff.setValue(float(cyc.get("empty_diff", 12.0) or 12.0))
            self.sp_present_frames.setValue(int(cyc.get("present_frames", 4) or 4))
            self.sp_absent_frames.setValue(int(cyc.get("absent_frames", 10) or 10))
            self.lb_empty_ref.setText(str(cyc.get("empty_ref") or "未设置"))
            flow = cyc.get("flow") or {}
            idx = self.cb_flow_dir.findData(str(flow.get("direction", "ltr")))
            self.cb_flow_dir.setCurrentIndex(max(0, idx))
            idx = self.cb_flow_check.findData(str(flow.get("dir_check", "strict")))
            self.cb_flow_check.setCurrentIndex(max(0, idx))
            idx = self.cb_flow_arrive.findData(str(flow.get("arrive_mode", "inside")))
            self.cb_flow_arrive.setCurrentIndex(max(0, idx))
            self.sp_flow_hold.setValue(float(flow.get("arrive_hold_s", 1.0) or 0.0))
            self.sp_flow_angle.setValue(int(float(flow.get("angle_tol_deg", 35) or 35)))
            self.sp_flow_travel.setValue(int(float(flow.get("min_travel_px", 30) or 0)))
            self.sp_flow_area.setValue(float(flow.get("arrive_area_ratio", 0.45) or 0.45))
            self.sp_flow_pad.setValue(int(float(flow.get("window_pad_pct", 15) or 0)))
            self.sp_flow_arrive_timeout.setValue(
                int(float(flow.get("arrive_timeout_s", 30) or 0)))
            self.sp_flow_exit_timeout.setValue(
                int(float(flow.get("exit_timeout_s", 60) or 0)))
            self.lb_flow_ref.setText(str(flow.get("ref") or "未设置"))
            self._flow_window_cfg = list(flow.get("window") or [])
            self._update_flow_window_label()
            self._fill_identity_choices()
            self.ed_operator.setText(str(rec.get("operator", "")))
            self.ed_shift.setText(str(rec.get("shift", "")))
            self._update_roster_summary()
            legacy = int(rec.get("retention_days", 0) or 0)
            self.sp_retention.setValue(int(rec.get("retention_ok_days", legacy) or 0))
            self.sp_retention_ng.setValue(int(rec.get("retention_ng_days", legacy) or 0))
            self.sp_max_total_gb.setValue(float(rec.get("max_total_gb", 0.0) or 0.0))
            thumbs = rec.get("thumbnails") or {}
            self.ck_thumbs.setChecked(bool(thumbs.get("enabled", False)))
            self.sp_thumb_px.setValue(int(thumbs.get("step_px", 200) or 200))
            self.ck_thumb_ng_full.setChecked(
                bool(thumbs.get("ng_full_frame", True)))
            self.ck_alarm_cycle.setChecked(bool(alarm.get("cycle_over", True)))
            self.ck_alarm_step.setChecked(bool(alarm.get("step_over", True)))
            self.ck_alarm_track.setChecked(bool(alarm.get("track_lost", True)))
            self.ck_alarm_clip.setChecked(bool(alarm.get("clip_failed", True)))
            self.ck_alarm_disk.setChecked(bool(alarm.get("disk_low", True)))
            self.sp_toast.setValue(int(alarm.get("toast_seconds", 6) or 0))
            self.ck_sound.setChecked(bool(alarm.get("sound", False)))
            self.sp_alarm_cooldown.setValue(
                float(alarm.get("cooldown_s", 0.0) or 0.0))
            self.sp_repeat_notice.setValue(
                int(float(alarm.get("repeat_notice_s", 30.0) or 0.0)))
            self.ck_critical_bypass.setChecked(
                bool(alarm.get("critical_bypass", True)))
            self.ck_record.setChecked(bool(out.get("record", False)))
            self.ed_out_dir.setText(str(out.get("dir", "out") or "out"))
            self.sp_out_scale.setValue(float(out.get("out_scale", 1.0) or 1.0))
            clip = out.get("clip") or {}
            self.ck_clip.setChecked(bool(clip.get("enabled", True)))
            idx = self.cb_clip_policy.findData(str(clip.get("policy", "all")))
            self.cb_clip_policy.setCurrentIndex(max(0, idx))
            self.sp_clip_sample.setValue(int(clip.get("sample_every", 10) or 10))
            self.sp_clip_scale.setValue(float(clip.get("scale", 0.667) or 0.667))
            self.sp_clip_fps.setValue(int(float(clip.get("fps", 15) or 15)))
            idx = self.cb_clip_codec.findData(str(clip.get("codec", "auto")))
            self.cb_clip_codec.setCurrentIndex(max(0, idx))
            self.sp_post_roll.setValue(float(clip.get("post_roll_s", 3.0) or 0.0))
            self.sp_clip_max_mb.setValue(int(float(clip.get("max_clip_mb", 500) or 500)))
            self.sp_min_free_gb.setValue(float(clip.get("min_free_gb", 2.0) or 0.0))
        finally:
            self._loading = False
        self._update_storage_labels()
        self._dirty = False
        self._sync_dirty_ui()

    def _collect(self) -> dict:
        cfg = copy.deepcopy(self._cfg)
        live = cfg.setdefault("live", {})
        alarm = cfg.setdefault("alarm", {})
        rec = cfg.setdefault("records", {})
        out = cfg.setdefault("output", {})
        live["start_page"] = str(self.cb_start_page.currentData() or "live")
        live["default_station"] = str(self.cb_default_station.currentData() or "")
        live["default_recipe"] = str(self.cb_default_recipe.currentData() or "")
        live["auto_start"] = bool(self.ck_auto_start.isChecked())
        live["view"] = str(self.cb_view.currentData() or "raw")
        live["overlay"] = {key: box.isChecked() for key, box in self.overlay_boxes.items()}
        cfg["hot_reload"] = bool(self.ck_hot_reload.isChecked())
        cyc = cfg.setdefault("cycle", {})
        cyc["mode"] = str(self.cb_cycle_mode.currentData() or "manual")
        cyc["pre_roll_s"] = float(self.sp_pre_roll.value())
        cyc["auto_next"] = bool(self.ck_auto_next.isChecked())
        cyc["http_host"] = self.ed_http_host.text().strip() or "127.0.0.1"
        cyc["http_port"] = int(self.sp_http_port.value())
        cyc["http_token"] = self.ed_http_token.text().strip()
        cyc["empty_diff"] = float(self.sp_empty_diff.value())
        cyc["present_frames"] = int(self.sp_present_frames.value())
        cyc["absent_frames"] = int(self.sp_absent_frames.value())
        flow = cyc.setdefault("flow", {})
        flow["direction"] = str(self.cb_flow_dir.currentData() or "ltr")
        flow["dir_check"] = str(self.cb_flow_check.currentData() or "strict")
        flow["arrive_mode"] = str(self.cb_flow_arrive.currentData() or "inside")
        flow["arrive_hold_s"] = float(self.sp_flow_hold.value())
        flow["angle_tol_deg"] = int(self.sp_flow_angle.value())
        flow["min_travel_px"] = int(self.sp_flow_travel.value())
        flow["arrive_area_ratio"] = float(self.sp_flow_area.value())
        flow["window_pad_pct"] = int(self.sp_flow_pad.value())
        flow["arrive_timeout_s"] = int(self.sp_flow_arrive_timeout.value())
        flow["exit_timeout_s"] = int(self.sp_flow_exit_timeout.value())
        # ref/window 由「采集流向空场基准 / 恢复自动检测窗」维护，这里不动
        cyc.setdefault("pre_roll_fps", 5.0)
        cyc.setdefault("empty_ref", "")
        rec["operator"] = self.ed_operator.text().strip()
        rec["shift"] = self.ed_shift.text().strip()
        # 名单已迁到 roster.json；保存时清掉旧 app.json 里的重复键
        for key in ("operators", "shifts", "manual_reasons"):
            rec.pop(key, None)
        rec["retention_ok_days"] = int(self.sp_retention.value())
        rec["retention_ng_days"] = int(self.sp_retention_ng.value())
        rec["retention_days"] = max(int(self.sp_retention.value()),
                                    int(self.sp_retention_ng.value()))
        rec["max_total_gb"] = float(self.sp_max_total_gb.value())
        thumbs = rec.setdefault("thumbnails", {})
        thumbs["enabled"] = bool(self.ck_thumbs.isChecked())
        thumbs["step_px"] = int(self.sp_thumb_px.value())
        thumbs["ng_full_frame"] = bool(self.ck_thumb_ng_full.isChecked())
        alarm["cycle_over"] = bool(self.ck_alarm_cycle.isChecked())
        alarm["step_over"] = bool(self.ck_alarm_step.isChecked())
        alarm["track_lost"] = bool(self.ck_alarm_track.isChecked())
        alarm["clip_failed"] = bool(self.ck_alarm_clip.isChecked())
        alarm["disk_low"] = bool(self.ck_alarm_disk.isChecked())
        alarm["toast_seconds"] = int(self.sp_toast.value())
        alarm["sound"] = bool(self.ck_sound.isChecked())
        alarm["cooldown_s"] = float(self.sp_alarm_cooldown.value())
        alarm["repeat_notice_s"] = int(self.sp_repeat_notice.value())
        alarm["critical_bypass"] = bool(self.ck_critical_bypass.isChecked())
        out["record"] = bool(self.ck_record.isChecked())
        out["dir"] = self.ed_out_dir.text().strip() or "out"
        out["out_scale"] = float(self.sp_out_scale.value())
        clip = out.setdefault("clip", {})
        clip["enabled"] = bool(self.ck_clip.isChecked())
        clip["policy"] = str(self.cb_clip_policy.currentData() or "all")
        clip["sample_every"] = int(self.sp_clip_sample.value())
        clip["scale"] = float(self.sp_clip_scale.value())
        clip["fps"] = float(self.sp_clip_fps.value())
        clip["codec"] = str(self.cb_clip_codec.currentData() or "auto")
        clip["post_roll_s"] = float(self.sp_post_roll.value())
        clip["max_clip_mb"] = int(self.sp_clip_max_mb.value())
        clip["min_free_gb"] = float(self.sp_min_free_gb.value())
        return cfg

    def save(self) -> bool:
        from scope.config.roster import validate_roster
        errors = validate_roster(self._roster)
        if errors:
            QMessageBox.warning(self, "保存设置",
                                "主数据有误：\n\n" + "\n".join(errors[:8]))
            return False
        cfg = self._collect()
        try:
            self.store.save_roster(self._roster)
            self.store.save_app(cfg)
            self.store.mark_clean()
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "保存设置", f"写入失败：{exc}")
            return False
        self._cfg = cfg
        self._dirty = False
        self._sync_dirty_ui()
        self.settingsChanged.emit(cfg)
        if self.events is not None:
            self.events.info("系统设置已保存", source="CONFIG", kind="app_saved")
        self.status.setText("设置已保存；视图/叠加/报警策略立即生效，"
                            "默认工位/配方/自动检测在下次启动生效，"
                            "录像与分件参数在下次开始检测生效。")
        self._update_storage_labels()
        return True

    def _restore_defaults(self) -> None:
        from scope.config.store import DEFAULT_APP
        if QMessageBox.question(self, "恢复默认",
                                "把界面设置恢复为默认值？不会动工位/配方/标定，"
                                "也不会动人员/班次/原因主数据。",
                                QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return
        self._cfg = copy.deepcopy(DEFAULT_APP)
        self._load_form(self._cfg)
        self._dirty = True
        self._sync_dirty_ui()

    def _mark_dirty(self, *_args) -> None:
        if self._loading:
            return
        self._dirty = True
        self._sync_dirty_ui()

    def set_empty_ref(self, path: str) -> None:
        """主窗口采集空场基准后回填；仍需点保存设置才写入 app.json。"""
        self._cfg.setdefault("cycle", {})["empty_ref"] = str(path)
        self.lb_empty_ref.setText(str(path))
        self._mark_dirty()
        self.status.setText("空场基准已更新 · 点「保存设置」后生效")

    def set_flow_ref(self, path: str, window: list | tuple | None = None) -> None:
        """主窗口采集流向空场基准后回填；同时固定检测窗。"""
        flow = self._cfg.setdefault("cycle", {}).setdefault("flow", {})
        flow["ref"] = str(path)
        if window is not None:
            flow["window"] = [float(v) for v in window]
            self._flow_window_cfg = list(flow["window"])
        self.lb_flow_ref.setText(str(path))
        self._update_flow_window_label()
        self._mark_dirty()
        self.status.setText("流向空场基准已更新 · 点「保存设置」后生效")

    def _restore_flow_window(self) -> None:
        flow = self._cfg.setdefault("cycle", {}).setdefault("flow", {})
        flow["window"] = []
        self._flow_window_cfg = []
        self._update_flow_window_label()
        self._mark_dirty()
        self.status.setText("已恢复自动检测窗 · 点「保存设置」后生效")

    def _update_flow_window_label(self) -> None:
        if not hasattr(self, "lb_flow_window"):
            return
        win = getattr(self, "_flow_window_cfg", [])
        if len(win) == 4:
            self.lb_flow_window.setText(
                "固定：x={:.4f}, y={:.4f}, w={:.4f}, h={:.4f}（归一化）".format(
                    float(win[0]), float(win[1]), float(win[2]), float(win[3])))
        else:
            pad = int(self.sp_flow_pad.value()) if hasattr(self, "sp_flow_pad") else 15
            self.lb_flow_window.setText(f"自动（按标定工件平面外扩 {pad}%）")

    # ------------------------------------------------------------ 备份/恢复/清理
    def _backup_config(self) -> bool:
        root = Path(self.store.root)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = Path("backups")
        backup_dir.mkdir(parents=True, exist_ok=True)
        target = backup_dir / f"config_{stamp}.zip"
        try:
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
                for path in root.rglob("*"):
                    if path.is_file() and not path.name.endswith(".tmp"):
                        zf.write(path, Path("config") / path.relative_to(root))
        except OSError as exc:
            QMessageBox.critical(self, "备份配置", f"备份失败：{exc}")
            return False
        self.lb_backup.setText(f"已备份到 {target}")
        self.lb_backup.show()
        if self.events is not None:
            self.events.info(f"配置已备份 {target}", source="CONFIG", kind="backup")
        return True

    def _restore_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择配置备份", "backups",
                                              "ZIP (*.zip)")
        if not path:
            return
        if QMessageBox.question(
                self, "恢复配置",
                "恢复会覆盖当前 config/ 中同名文件，并先自动备份当前配置。\n"
                "检测会先停止。继续吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.restore_from_zip(path)

    def restore_from_zip(self, path: str | Path) -> bool:
        """校验并恢复一份配置备份；失败时不改动当前 config/。"""
        tmp = None
        try:
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
                safe = []
                for name in names:
                    pure = Path(name)
                    if pure.is_absolute() or ".." in pure.parts:
                        raise ValueError(f"压缩包包含非法路径 {name}")
                    if name.startswith("config/") and not name.endswith("/"):
                        safe.append(name)
                if not safe:
                    raise ValueError("压缩包里没有 config/ 文件")
                tmp = Path(tempfile.mkdtemp(prefix="scope_restore_"))
                for name in safe:
                    zf.extract(name, tmp)
                self._validate_tree(tmp / "config")
        except Exception as exc:
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)
            QMessageBox.critical(self, "恢复配置", f"备份无效：{exc}")
            return False
        self.stop_engine()
        if not self._backup_config():
            return False
        root = Path(self.store.root)
        copied = 0
        try:
            for src in (tmp / "config").rglob("*"):
                if not src.is_file():
                    continue
                rel = src.relative_to(tmp / "config")
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied += 1
        except OSError as exc:
            QMessageBox.critical(self, "恢复配置", f"复制失败：{exc}")
            return False
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.store.mark_clean()
        self._cfg = copy.deepcopy(self.store.load_app())
        self._roster = self.store.load_roster()
        self._load_form(self._cfg)
        self.status.setText(f"已恢复 {copied} 个配置文件；请重新开始检测。")
        if self.events is not None:
            self.events.info(f"配置已从备份恢复：{path}", source="CONFIG",
                             kind="restore")
        self.configRestored.emit()
        return True

    @staticmethod
    def _validate_tree(root: Path) -> None:
        if not root.exists():
            raise ValueError("缺少 config/ 目录")
        for path in root.rglob("*.json"):
            data = read_json(path)
            rel = path.relative_to(root)
            if rel.parts[0] == "stations":
                if not isinstance(data, dict):
                    raise ValueError(f"{path.name} 不是 JSON 对象")
                station_from_dict(data)
            elif rel.parts[0] == "recipes":
                if not isinstance(data, dict):
                    raise ValueError(f"{path.name} 不是 JSON 对象")
                recipe_from_dict(data)
            elif rel.parts[0] == "calib":
                if not isinstance(data, dict):
                    raise ValueError(f"{path.name} 不是 JSON 对象")
                calibration_from_dict(data)

    def _update_storage_labels(self, *_args) -> None:
        if not hasattr(self, "storage_metrics"):
            return
        try:
            stats = self.records.storage_stats()
            self.storage_metrics.set_metrics([
                ("记录", stats["records"], "条"),
                ("录像", stats["videos"], "个"),
                ("缩略图", stats.get("thumbs", 0), "张"),
                ("占用", f"{stats['used_gb']:.2f}", "GB"),
                ("磁盘剩余", f"{stats['free_gb']:.1f}", "GB"),
            ])
            est = self.records.estimate_clip({
                "scale": self.sp_clip_scale.value(),
                "fps": self.sp_clip_fps.value(),
                "codec": self.cb_clip_codec.currentData(),
            }, cycle_s=60.0, cycles_per_day=500)
            self.lb_estimate.setText(
                f"约 {est['mb_per_cycle']:.1f} MB/件（按 60s）· "
                f"500 件/天约 {est['gb_per_day']:.2f} GB/天 · "
                f"约 {est['mbps']:.1f} Mbps")
        except Exception:
            pass

    def _cleanup(self) -> None:
        ok_days = int(self.sp_retention.value())
        ng_days = int(self.sp_retention_ng.value())
        max_total = float(self.sp_max_total_gb.value())
        if ok_days <= 0 and ng_days <= 0 and max_total <= 0:
            QMessageBox.information(
                self, "清理",
                "请先设置 OK/NG 保留天数，或设置录像总量上限。")
            return
        if QMessageBox.question(
                self, "清理旧数据",
                f"按策略清理记录与录像？\nOK：{ok_days} 天，NG：{ng_days} 天，"
                f"总量上限：{max_total:.0f} GB。\n此操作不可撤销。",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            result = self.records.cleanup_policy(ok_days, ng_days, max_total)
            orphan = self.records.cleanup_orphans()
            logs = 0
            if ok_days > 0 or ng_days > 0:
                logs = self.events.cleanup(max(ok_days, ng_days, 1))
            self.status.setText(
                f"已清理记录 {result.get('removed', 0)} 条、"
                f"孤儿文件 {orphan.get('removed', 0)} 个、日志 {logs} 个文件。")
        except Exception as exc:
            QMessageBox.critical(self, "清理", f"清理失败：{exc}")
        finally:
            QApplication.restoreOverrideCursor()
        self._update_storage_labels()

    def _open_path(self, path) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    # ------------------------------------------------------------ 生命周期
    def on_show(self) -> None:
        if not self._dirty:
            self.refresh_choices()
            self.lb_records.setText(str(self.records.root))
            self.lb_logs.setText(str(self.events.root))
        self._update_storage_labels()

    def on_config_changed(self) -> None:
        if self._dirty:
            self.status.setText("外部配置已变更；当前设置页有未保存修改，保存前请核对。")
            return
        self._cfg = copy.deepcopy(self.store.load_app())
        self._load_form(self._cfg)
        self.lb_records.setText(str(self.records.root))
        self.lb_logs.setText(str(self.events.root))

    def has_unsaved(self) -> bool:
        return bool(self._dirty)

    def save_pending(self) -> bool:
        """离开页面时保存设置；与点「保存设置」同效。"""
        return self.save()

    def revert_pending(self) -> bool:
        """放弃未保存修改：从 app.json / roster.json 重新载入并重建表单。"""
        try:
            self._cfg = copy.deepcopy(self.store.load_app())
            self._roster = self.store.load_roster()
            self._load_form(self._cfg)
            self._dirty = False
            self._sync_dirty_ui()
        except Exception:
            return False
        return True

    def confirm_discard(self) -> bool:
        if not self._dirty:
            return True
        reply = QMessageBox.question(self, "设置未保存",
                                     "设置页有未保存修改，放弃吗？",
                                     QMessageBox.Yes | QMessageBox.No,
                                     QMessageBox.No)
        if reply == QMessageBox.Yes:
            return self.revert_pending()
        return False

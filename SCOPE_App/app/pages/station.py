"""工位管理页：不写代码完成工位的新建/克隆/编辑/导入导出与相机探测。"""
from __future__ import annotations

import copy
import re
from dataclasses import asdict
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QFrame, QHBoxLayout,
                               QInputDialog, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton,
                               QScrollArea, QSpinBox, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)

from scope.config import CameraConfig, Station, validate_station
from scope.config.schema import read_json, station_from_dict, write_json

from .. import theme
from ..dialogs.marker_dialog import MarkerDialog
from ..dialogs.source_dialog import grab_frame, probe_camera, probe_file, probe_stream
from ..services.events import EventBus
from ..services.jobs import JobRunner
from ..services.records import RecordStore
from ..widgets.common import bgr_to_qimage, Card, hline
from .base import PageBase

ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,24}$")

# 相机分辨率快捷预设：只负责回填宽高，具体生效仍走相机参数下发。
RESOLUTION_PRESETS = (
    (2448, 2048, "2448×2048（海康原生）"),
    (1920, 1080, "1920×1080（1080p）"),
    (1280, 720, "1280×720（720p）"),
    (1024, 768, "1024×768"),
    (640, 480, "640×480"),
)
CUSTOM_RES_LABEL = "自定义"

# 相机帧率快捷预设：连续采集时下发到相机，触发模式由外部节奏决定。
FPS_PRESETS = (
    (80.0, "80 fps（海康最高）"),
    (60.0, "60 fps"),
    (30.0, "30 fps"),
    (25.0, "25 fps"),
    (20.0, "20 fps"),
    (15.0, "15 fps"),
    (10.0, "10 fps"),
)
CUSTOM_FPS_LABEL = "自定义"


class StationPage(PageBase):
    """工位列表 + 编辑表单。"""

    stationsChanged = Signal(str)      # 已保存，参数为工位 id
    stationApplied = Signal(str)       # 保存并要求主程序切换/重建

    def __init__(self, store, records: RecordStore | None = None,
                 events: EventBus | None = None, app_cfg_getter=None,
                 parent=None) -> None:
        super().__init__(parent)
        self.store = store
        self.records = records
        self.events = events
        self.app_cfg_getter = app_cfg_getter or (lambda: {})
        self._current: Station | None = None
        self._dirty = False
        self._loading = False
        self._last_frame = None
        self._cameras: list = []
        self._cam_idx = -1
        self.jobs = JobRunner(self)
        self._build_ui()
        self._wire_jobs()
        self.refresh_stations()

    # ------------------------------------------------------------ 构建
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)
        root.addWidget(self._build_toolbar())
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([300, 900])
        root.addWidget(splitter, 1)
        self.status = QLabel("选择左侧工位开始编辑")
        self.status.setProperty("role", "dim")
        root.addWidget(self.status)

    def _build_toolbar(self) -> QWidget:
        bar = QFrame()
        h = QHBoxLayout(bar)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        self._toolbar_buttons: dict[str, QPushButton] = {}
        for text, slot, role in (
                ("新建", self._new_station, "primary"),
                ("克隆", self._clone_station, "tool"),
                ("导入", self._import_station, "tool"),
                ("导出", self._export_station, "tool"),
                ("删除", self._delete_station, "danger")):
            btn = QPushButton(text)
            btn.setProperty("role", role)
            btn.clicked.connect(slot)
            h.addWidget(btn)
            self._toolbar_buttons[text] = btn
        h.addStretch(1)
        self.btn_save = QPushButton("保存")
        self.btn_save.setProperty("role", "primary")
        self.btn_save.clicked.connect(lambda: self._save(apply=False))
        self.btn_apply = QPushButton("保存并应用")
        self.btn_apply.clicked.connect(lambda: self._save(apply=True))
        h.addWidget(self.btn_save)
        h.addWidget(self.btn_apply)
        return bar

    def _build_left(self) -> QWidget:
        host = QWidget()
        v = QVBoxLayout(host)
        v.setContentsMargins(0, 0, 8, 0)
        v.setSpacing(6)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索工位 id / 名称 / 产线")
        self.search.textChanged.connect(self._filter_list)
        v.addWidget(self.search)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._on_select)
        v.addWidget(self.list, 1)
        hint = QLabel("删除最后一个工位、或删除仍被配方引用的工位会被阻止。")
        hint.setWordWrap(True)
        hint.setProperty("role", "dim")
        v.addWidget(hint)
        return host

    def _build_right(self) -> QWidget:
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_basic_tab(), "基础")
        self.tabs.addTab(self._build_camera_tab(), "相机")
        self.tabs.addTab(self._build_tracking_tab(), "跟踪")
        self.tabs.addTab(self._build_binding_tab(), "绑定")
        self.tabs.addTab(self._build_policy_tab(), "策略")
        return self.tabs

    def _scroll_form(self, layout: QFormLayout) -> QWidget:
        host = QWidget()
        outer = QVBoxLayout(host)
        outer.setContentsMargins(0, 0, 0, 0)
        body = QWidget()
        body.setLayout(layout)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)
        layout.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        return host

    def _build_basic_tab(self) -> QWidget:
        form = QFormLayout()
        self.ed_id = QLineEdit()
        self.ed_id.setReadOnly(True)
        self.ed_name = QLineEdit()
        self.ed_line = QLineEdit()
        self.ed_segment = QLineEdit()
        form.addRow("工位 ID", self.ed_id)
        form.addRow("名称", self.ed_name)
        form.addRow("产线", self.ed_line)
        form.addRow("工序段", self.ed_segment)
        note = QLabel("ID 创建后只读；需要新编号请用「克隆」。")
        note.setProperty("role", "dim")
        form.addRow("", note)
        for widget in (self.ed_name, self.ed_line, self.ed_segment):
            widget.textChanged.connect(self._mark_dirty)
        return self._scroll_form(form)

    def _build_camera_tab(self) -> QWidget:
        host = QWidget()
        outer = QVBoxLayout(host)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        # ---- 相机列表（多视角） ----
        list_row = QHBoxLayout()
        self.cam_list = QListWidget()
        self.cam_list.setMaximumHeight(112)
        self.cam_list.currentRowChanged.connect(self._on_cam_selected)
        list_row.addWidget(self.cam_list, 1)
        btn_col = QVBoxLayout()
        self.btn_cam_add = QPushButton("新增")
        self.btn_cam_clone = QPushButton("克隆")
        self.btn_cam_del = QPushButton("删除")
        for b in (self.btn_cam_add, self.btn_cam_clone, self.btn_cam_del):
            b.setProperty("role", "tool")
            btn_col.addWidget(b)
        btn_col.addStretch(1)
        list_row.addLayout(btn_col)
        move_col = QVBoxLayout()
        self.btn_cam_up = QPushButton("上移")
        self.btn_cam_down = QPushButton("下移")
        for b in (self.btn_cam_up, self.btn_cam_down):
            b.setProperty("role", "tool")
            move_col.addWidget(b)
        move_col.addStretch(1)
        list_row.addLayout(move_col)
        outer.addLayout(list_row)
        self.btn_cam_add.clicked.connect(self._add_camera)
        self.btn_cam_clone.clicked.connect(self._clone_camera)
        self.btn_cam_del.clicked.connect(self._delete_camera)
        self.btn_cam_up.clicked.connect(lambda: self._move_camera(-1))
        self.btn_cam_down.clicked.connect(lambda: self._move_camera(1))

        form = QFormLayout()
        self.ed_cam_id = QLineEdit()
        self.ed_cam_id.setPlaceholderText("CAM1")
        self.ed_cam_name = QLineEdit()
        self.ed_cam_name.setPlaceholderText("俯视 / 侧视 / 全景")
        form.addRow("视角 ID", self.ed_cam_id)
        form.addRow("名称", self.ed_cam_name)

        flags = QWidget()
        hf = QHBoxLayout(flags)
        hf.setContentsMargins(0, 0, 0, 0)
        self.ck_cam_enabled = QCheckBox("启用")
        self.ck_cam_required = QCheckBox("必需")
        self.ck_cam_required.setToolTip(
            "必需视角：开件前没有画面/跟踪丢失会阻止开件；运行中失效会报警并按未完成收尾。")
        hf.addWidget(self.ck_cam_enabled)
        hf.addWidget(self.ck_cam_required)
        hf.addStretch(1)
        form.addRow("状态", flags)

        self.cb_cam_role = QComboBox()
        self.cb_cam_role.addItem("主视角", "primary")
        self.cb_cam_role.addItem("细节视角", "detail")
        self.cb_cam_role.addItem("全景视角", "overview")
        form.addRow("角色", self.cb_cam_role)

        self.cb_source = QComboBox()
        self.cb_source.addItem("视频文件", "file")
        self.cb_source.addItem("摄像头", "device")
        self.cb_source.addItem("RTSP / 网络流", "rtsp")
        self.cb_source.addItem("海康工业相机（MVS）", "hik")
        self.cb_source.currentIndexChanged.connect(self._on_source_changed)
        form.addRow("源类型", self.cb_source)

        self.cb_mono = QComboBox()
        self.cb_mono.addItem("彩色（现有方案）", False)
        self.cb_mono.addItem("黑白 / 灰度（实验）", True)
        self.cb_mono.setToolTip(
            "黑白模式：采集后压成灰度，手部改用前景+亮度，贴纸走实验性灰度判定。\n"
            "现有彩色方案不受影响；切换后需重新开始检测。")
        form.addRow("识别模式", self.cb_mono)
        self.cb_mono.currentIndexChanged.connect(self._mark_dirty)
        self.cb_mono.currentIndexChanged.connect(self._refresh_binding)

        self.ed_file = QLineEdit()
        self.btn_browse = QPushButton("浏览…")
        self.btn_browse.clicked.connect(self._browse_file)
        row_file = QWidget()
        hf = QHBoxLayout(row_file)
        hf.setContentsMargins(0, 0, 0, 0)
        hf.addWidget(self.ed_file, 1)
        hf.addWidget(self.btn_browse)
        form.addRow("视频文件", row_file)
        self.ed_file.textChanged.connect(self._mark_dirty)

        self.sp_device = QSpinBox()
        self.sp_device.setRange(0, 16)
        form.addRow("摄像头序号", self.sp_device)
        self.sp_device.valueChanged.connect(self._mark_dirty)

        self.cb_backend = QComboBox()
        self.cb_backend.addItem("自动", "auto")
        self.cb_backend.addItem("DirectShow", "dshow")
        self.cb_backend.addItem("Media Foundation", "msmf")
        self.cb_backend.setToolTip(
            "多路 USB 相机建议 DirectShow；同一个 USB 控制器带宽不够时，"
            "优先把 FOURCC 设为 MJPG 或降到 720p。")
        form.addRow("采集后端", self.cb_backend)

        self.cb_fourcc = QComboBox()
        self.cb_fourcc.setEditable(True)
        for item in ("", "MJPG", "YUY2"):
            self.cb_fourcc.addItem(item or "相机默认", item)
        self.cb_fourcc.setToolTip("多路 1080p 建议 MJPG；YUY2 会占满 USB 带宽。")
        form.addRow("FOURCC", self.cb_fourcc)

        self.sp_buffer = QSpinBox()
        self.sp_buffer.setRange(1, 8)
        self.sp_buffer.setToolTip("采集缓冲帧数；1=最低延迟，部分后端会忽略。")
        form.addRow("缓冲帧数", self.sp_buffer)

        self.ed_rtsp = QLineEdit()
        self.ed_rtsp.setPlaceholderText("rtsp://…")
        form.addRow("RTSP 地址", self.ed_rtsp)
        self.ed_rtsp.textChanged.connect(self._mark_dirty)

        # ---- 海康 USB3 Vision（MVS SDK）----
        self.cb_hik_dev = QComboBox()
        self.cb_hik_dev.setMinimumContentsLength(22)
        self.btn_hik_scan = QPushButton("扫描")
        self.btn_hik_scan.clicked.connect(self._scan_hik)
        row_hik = QWidget()
        hh = QHBoxLayout(row_hik)
        hh.setContentsMargins(0, 0, 0, 0)
        hh.addWidget(self.cb_hik_dev, 1)
        hh.addWidget(self.btn_hik_scan)
        form.addRow("海康序列号", row_hik)
        self.sp_exposure_us = QDoubleSpinBox()
        self.sp_exposure_us.setRange(0.0, 1000000.0)
        self.sp_exposure_us.setDecimals(1)
        self.sp_exposure_us.setSuffix(" μs")
        self.sp_exposure_us.setToolTip("海康曝光时间，单位微秒（与上方 OpenCV 曝光标度无关）。")
        form.addRow("海康曝光", self.sp_exposure_us)
        self.sp_gain_db = QDoubleSpinBox()
        self.sp_gain_db.setRange(0.0, 48.0)
        self.sp_gain_db.setDecimals(1)
        self.sp_gain_db.setSuffix(" dB")
        form.addRow("海康增益", self.sp_gain_db)
        row_rgb = QWidget()
        hrgb = QHBoxLayout(row_rgb)
        hrgb.setContentsMargins(0, 0, 0, 0)
        hrgb.setSpacing(4)
        self.sp_color_r = QDoubleSpinBox()
        self.sp_color_g = QDoubleSpinBox()
        self.sp_color_b = QDoubleSpinBox()
        for name, spin in (("R", self.sp_color_r), ("G", self.sp_color_g),
                           ("B", self.sp_color_b)):
            spin.setRange(0.25, 4.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.05)
            spin.setSuffix("×")
            spin.setToolTip(
                "软件 RGB 配色增益，1.00=不调整；用于校正白平衡偏色（仅海康相机生效）")
            spin.valueChanged.connect(self._mark_dirty)
            hrgb.addWidget(QLabel(name))
            hrgb.addWidget(spin)
        hrgb.addStretch(1)
        form.addRow("RGB 配色", row_rgb)
        self.cb_trigger = QComboBox()
        self.cb_trigger.addItem("连续采集", "continuous")
        self.cb_trigger.addItem("软件触发", "software")
        self.cb_trigger.addItem("硬触发 Line0", "line0")
        form.addRow("触发方式", self.cb_trigger)

        self.cb_res_preset = QComboBox()
        self.cb_res_preset.setToolTip(
            "常用分辨率快捷填充；手动修改宽/高后自动回到“自定义”。")
        for w, h, label in RESOLUTION_PRESETS:
            self.cb_res_preset.addItem(label, (w, h))
        self.cb_res_preset.addItem(CUSTOM_RES_LABEL, None)
        self.sp_width = QSpinBox()
        self.sp_width.setRange(0, 8192)
        self.sp_height = QSpinBox()
        self.sp_height.setRange(0, 8192)
        row_res = QWidget()
        hr = QHBoxLayout(row_res)
        hr.setContentsMargins(0, 0, 0, 0)
        hr.addWidget(self.cb_res_preset)
        hr.addWidget(self.sp_width)
        hr.addWidget(QLabel("×"))
        hr.addWidget(self.sp_height)
        hr.addStretch(1)
        form.addRow("分辨率", row_res)
        self.sp_width.valueChanged.connect(self._on_res_spin_changed)
        self.sp_height.valueChanged.connect(self._on_res_spin_changed)
        self.cb_res_preset.currentIndexChanged.connect(self._on_res_preset_changed)
        self._sync_res_preset()

        self.cb_fps_preset = QComboBox()
        self.cb_fps_preset.setToolTip(
            "常用帧率快捷填充；手动修改后自动回到“自定义”。\n"
            "连续采集模式按所选帧率下发；软件/硬触发模式由外部触发节奏决定。\n"
            "不确定相机支持哪一档时，选完后点「探测当前源」，实际与请求不一致会提示。")
        for fps, label in FPS_PRESETS:
            self.cb_fps_preset.addItem(label, fps)
        self.cb_fps_preset.addItem(CUSTOM_FPS_LABEL, None)
        self.sp_fps = QDoubleSpinBox()
        self.sp_fps.setRange(0.0, 240.0)
        self.sp_fps.setDecimals(2)
        self.sp_fps.setSuffix(" fps")
        row_fps = QWidget()
        hfps = QHBoxLayout(row_fps)
        hfps.setContentsMargins(0, 0, 0, 0)
        hfps.addWidget(self.cb_fps_preset)
        hfps.addWidget(self.sp_fps)
        hfps.addStretch(1)
        form.addRow("帧率", row_fps)
        self.sp_fps.valueChanged.connect(self._on_fps_spin_changed)
        self.cb_fps_preset.currentIndexChanged.connect(self._on_fps_preset_changed)
        self._sync_fps_preset()

        self.ck_lock_exp = QCheckBox("锁定曝光")
        self.sp_exposure = QDoubleSpinBox()
        self.sp_exposure.setRange(-20.0, 20.0)
        self.sp_exposure.setDecimals(2)
        row_exp = QWidget()
        he = QHBoxLayout(row_exp)
        he.setContentsMargins(0, 0, 0, 0)
        he.addWidget(self.ck_lock_exp)
        he.addWidget(self.sp_exposure)
        he.addStretch(1)
        form.addRow("曝光", row_exp)
        self.ck_lock_exp.toggled.connect(self._mark_dirty)
        self.sp_exposure.valueChanged.connect(self._mark_dirty)
        self.ck_lock_wb = QCheckBox("启动时校正白平衡")
        self.ck_lock_wb.setToolTip(
            "勾选：每次打开相机先自动做一次白平衡后保持（推荐）；"
            "取消勾选：持续自动白平衡")
        form.addRow("白平衡", self.ck_lock_wb)
        self.ck_lock_wb.toggled.connect(self._mark_dirty)

        # ---- 标定视角状态 / 参考帧 ----
        self.lb_calib_view = QLabel("—")
        self.lb_calib_view.setWordWrap(True)
        self.lb_calib_view.setProperty("role", "dim")
        row_cal = QWidget()
        hc = QHBoxLayout(row_cal)
        hc.setContentsMargins(0, 0, 0, 0)
        hc.addWidget(self.lb_calib_view, 1)
        self.btn_ref_frame = QPushButton("抓取参考帧")
        self.btn_ref_frame.setProperty("role", "tool")
        self.btn_ref_frame.setToolTip(
            "把当前相机画面存为这个视角的参考帧；跟踪模板和检测区域都以它为准。")
        self.btn_ref_frame.clicked.connect(self._capture_reference)
        hc.addWidget(self.btn_ref_frame)
        self.btn_roi_redrawn = QPushButton("检测区域已重画")
        self.btn_roi_redrawn.setProperty("role", "tool")
        self.btn_roi_redrawn.setToolTip(
            "确认已按这个视角重画继承来的检测区域；清除预检里的“需重画”警告。")
        self.btn_roi_redrawn.setEnabled(False)
        self.btn_roi_redrawn.clicked.connect(self._mark_roi_redrawn)
        hc.addWidget(self.btn_roi_redrawn)
        form.addRow("标定", row_cal)

        row_test = QWidget()
        ht = QHBoxLayout(row_test)
        ht.setContentsMargins(0, 0, 0, 0)
        self.btn_probe = QPushButton("探测当前源")
        self.btn_preview = QPushButton("抓一帧预览")
        self.btn_live_preview = QPushButton("实时预览…")
        self.btn_live_preview.setProperty("role", "tool")
        self.btn_live_preview.setToolTip(
            "打开海康相机实时预览，实时调整曝光/增益；主程序检测时需先停止")
        self.btn_probe.clicked.connect(self._probe_source)
        self.btn_preview.clicked.connect(self._grab_preview)
        self.btn_live_preview.clicked.connect(self._open_live_preview)
        ht.addWidget(self.btn_probe)
        ht.addWidget(self.btn_preview)
        ht.addWidget(self.btn_live_preview)
        ht.addStretch(1)
        form.addRow("测试", row_test)

        row_marker = QWidget()
        hm = QHBoxLayout(row_marker)
        hm.setContentsMargins(0, 0, 0, 0)
        self.btn_marker = QPushButton("标记定位…")
        self.btn_marker.setProperty("role", "tool")
        self.btn_marker.setToolTip(
            "ArUco/AprilTag 工具定位：单标记或环绕 Board。默认关闭；\n"
            "打开后只作为“工具在哪”的空间信息，不改每环外观判定。")
        self.btn_marker.clicked.connect(self._open_marker_dialog)
        self.lbl_marker = QLabel("未配置")
        self.lbl_marker.setProperty("role", "dim")
        self.lbl_marker.setWordWrap(True)
        hm.addWidget(self.btn_marker)
        hm.addWidget(self.lbl_marker, 1)
        form.addRow("标记", row_marker)

        self.preview = QLabel("未抓取预览")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(180)
        self.preview.setStyleSheet(
            f"background:{theme.BG};border:1px solid {theme.LINE};color:{theme.DIM};")
        form.addRow("", self.preview)
        note = QLabel("探测/预览/实时预览会占用相机；如果主程序正在检测同一个相机，请先停止。"
                      "多路 USB 相机建议 DirectShow + MJPG，并把相机分散到不同 USB 控制器。\n"
                      "海康工业相机走 MVS SDK：先扫描并选择序列号；曝光单位 µs，"
                      "触发方式默认连续采集。\n"
                      "每个视角必须在标定文件里有同名视图；检测区域可以各画各的，组名保持一致。")
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        form.addRow("", note)
        for widget in (self.sp_device, self.sp_exposure,
                       self.sp_exposure_us, self.sp_gain_db, self.sp_buffer):
            widget.valueChanged.connect(self._mark_dirty)
        for widget in (self.ed_cam_id, self.ed_cam_name, self.cb_backend,
                       self.cb_fourcc):
            if hasattr(widget, "textChanged"):
                widget.textChanged.connect(self._mark_dirty)
            elif hasattr(widget, "currentTextChanged"):
                widget.currentTextChanged.connect(self._mark_dirty)
        self.cb_hik_dev.currentIndexChanged.connect(self._mark_dirty)
        self.cb_trigger.currentIndexChanged.connect(self._mark_dirty)
        self.ck_cam_enabled.toggled.connect(self._mark_dirty)
        self.ck_cam_required.toggled.connect(self._mark_dirty)
        self.cb_cam_role.currentIndexChanged.connect(self._mark_dirty)

        outer.addWidget(self._scroll_form(form), 1)
        return host

    def _build_tracking_tab(self) -> QWidget:
        form = QFormLayout()
        self.sp_scale = QDoubleSpinBox()
        self.sp_scale.setRange(0.1, 1.0)
        self.sp_scale.setSingleStep(0.05)
        self.sp_scale.setDecimals(2)
        self.cb_model = QComboBox()
        self.cb_model.addItem("similarity（4 自由度，推荐）", "similarity")
        self.cb_model.addItem("homography（8 自由度）", "homography")
        self.sp_features = QSpinBox()
        self.sp_features.setRange(20, 5000)
        self.sp_min_inliers = QSpinBox()
        self.sp_min_inliers.setRange(4, 500)
        self.sp_detect_scale = QDoubleSpinBox()
        self.sp_detect_scale.setRange(0.1, 1.0)
        self.sp_detect_scale.setSingleStep(0.05)
        self.sp_detect_scale.setDecimals(2)
        self.sp_ransac = QDoubleSpinBox()
        self.sp_ransac.setRange(0.1, 20.0)
        self.sp_ransac.setSingleStep(0.1)
        self.sp_ransac.setDecimals(1)
        self.sp_lost = QSpinBox()
        self.sp_lost.setRange(1, 30)
        form.addRow("跟踪缩放", self.sp_scale)
        form.addRow("运动模型", self.cb_model)
        form.addRow("特征点数", self.sp_features)
        form.addRow("最少内点", self.sp_min_inliers)
        form.addRow("检测缩放", self.sp_detect_scale)
        form.addRow("RANSAC 阈值", self.sp_ransac)
        form.addRow("丢失耐心", self.sp_lost)
        note = QLabel("实测相似变换（4 自由度）角点误差约 0.36px，"
                      "单应（8 自由度）约 2.5px；除非工件平面有明显透视变化，"
                      "否则保持 similarity。")
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        form.addRow("", note)
        for widget in (self.sp_scale, self.sp_features, self.sp_min_inliers,
                       self.sp_detect_scale, self.sp_ransac, self.sp_lost):
            widget.valueChanged.connect(self._mark_dirty)
        self.cb_model.currentIndexChanged.connect(self._mark_dirty)
        return self._scroll_form(form)

    def _build_binding_tab(self) -> QWidget:
        form = QFormLayout()
        self.cb_calib = QComboBox()
        self.cb_recipe = QComboBox()
        form.addRow("标定", self.cb_calib)
        form.addRow("生产配方", self.cb_recipe)
        self.binding_info = QLabel("—")
        self.binding_info.setWordWrap(True)
        self.binding_info.setStyleSheet(f"color:{theme.DIM};")
        form.addRow("校验", self.binding_info)
        note = QLabel("标定决定检测区域坐标；配方决定工步、阈值与顺序。"
                      "更换标定等于换一套检测区域，保存后需重新开始检测。")
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        form.addRow("", note)
        self.cb_calib.currentIndexChanged.connect(self._on_binding_changed)
        self.cb_calib.currentIndexChanged.connect(self._update_calib_view_label)
        self.cb_recipe.currentIndexChanged.connect(self._on_binding_changed)
        return self._scroll_form(form)

    def _build_policy_tab(self) -> QWidget:
        form = QFormLayout()
        self.sp_cycle_timeout = QDoubleSpinBox()
        self.sp_cycle_timeout.setRange(0.0, 3600.0)
        self.sp_cycle_timeout.setSuffix(" s")
        self.ck_record_clip = QCheckBox("记录本轮视频片段（预留）")
        self.ck_record_clip.setEnabled(False)
        self.sp_clip_pre = QDoubleSpinBox()
        self.sp_clip_pre.setRange(0.0, 60.0)
        self.sp_clip_pre.setSuffix(" s")
        self.sp_clip_post = QDoubleSpinBox()
        self.sp_clip_post.setRange(0.0, 60.0)
        self.sp_clip_post.setSuffix(" s")
        self.ck_stop_line = QCheckBox("连续 NG 停线（预留）")
        self.ck_stop_line.setEnabled(False)
        form.addRow("节拍上限", self.sp_cycle_timeout)
        form.addRow("录像", self.ck_record_clip)
        form.addRow("录像前/后", self._pair(self.sp_clip_pre, self.sp_clip_post))
        form.addRow("NG 策略", self.ck_stop_line)
        note = QLabel("节拍超限会在监控页报警；录像与停线当前只保存配置，"
                      "执行逻辑尚未接入。")
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        form.addRow("", note)
        for widget in (self.sp_cycle_timeout, self.sp_clip_pre, self.sp_clip_post):
            widget.valueChanged.connect(self._mark_dirty)
        self.ck_record_clip.toggled.connect(self._mark_dirty)
        self.ck_stop_line.toggled.connect(self._mark_dirty)
        return self._scroll_form(form)

    @staticmethod
    def _pair(a: QWidget, b: QWidget) -> QWidget:
        host = QWidget()
        h = QHBoxLayout(host)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(a)
        h.addWidget(b)
        h.addStretch(1)
        return host

    # ------------------------------------------------------------ 数据
    def refresh_stations(self, select_id: str = "") -> None:
        current = select_id or (self._current.id if self._current else "")
        self.list.blockSignals(True)
        self.list.clear()
        stations = self.store.list_stations()
        for st in stations:
            item = QListWidgetItem(f"{st.id}  {st.name}")
            item.setData(Qt.UserRole, st.id)
            item.setData(Qt.UserRole + 1,
                         f"{st.id} {st.name} {st.line} {st.segment}".lower())
            item.setToolTip(f"{st.line} / {st.segment} · 标定 {st.calibration_id}"
                            f" · 配方 {st.recipe_id}")
            self.list.addItem(item)
        self.list.blockSignals(False)
        if not stations:
            self._current = None
            self._set_enabled(False)
            self.status.setText("还没有工位配置")
            return
        target = None
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.UserRole) == current:
                target = i
                break
        self.list.setCurrentRow(target if target is not None else 0)
        if target is None and current:
            self.status.setText(f"工位 {current} 已不存在，已切到第一个工位")
        self._filter_list(self.search.text())

    def _filter_list(self, text: str) -> None:
        needle = (text or "").lower()
        visible = 0
        for i in range(self.list.count()):
            item = self.list.item(i)
            hay = f"{item.text()} {item.data(Qt.UserRole + 1) or ''}".lower()
            hidden = bool(needle) and needle not in hay
            item.setHidden(hidden)
            if not hidden:
                visible += 1
        if needle:
            if not self._dirty:
                self.status.setText(f"搜索「{text}」：匹配 {visible} 个工位")
        elif self._current is not None and not self._dirty:
            self.status.setText(f"已载入 {self._current.id} / {self._current.name}")

    def _on_select(self, current, _previous) -> None:
        if current is None:
            return
        if self._dirty and not self._maybe_discard():
            # 恢复选中项
            for i in range(self.list.count()):
                if self._current and self.list.item(i).data(Qt.UserRole) == self._current.id:
                    self.list.blockSignals(True)
                    self.list.setCurrentRow(i)
                    self.list.blockSignals(False)
                    break
            return
        sid = str(current.data(Qt.UserRole))
        station = self.store.load_station(sid)
        if station is None:
            self.status.setText(f"读取工位 {sid} 失败")
            return
        self._current = station_from_dict(asdict(station))
        self._load_form(self._current)
        self._dirty = False
        self.status.setText(f"已载入 {station.id} / {station.name}")
        self._refresh_binding()

    def _load_form(self, st: Station) -> None:
        self._loading = True
        try:
            self.ed_id.setText(st.id)
            self.ed_name.setText(st.name)
            self.ed_line.setText(st.line)
            self.ed_segment.setText(st.segment)
            self._cameras = copy.deepcopy(st.camera_list())
            self._cam_idx = -1
            self.sp_scale.setValue(float(st.tracking.scale))
            idx = self.cb_model.findData(st.tracking.model)
            self.cb_model.setCurrentIndex(max(0, idx))
            self.sp_features.setValue(int(st.tracking.n_features))
            self.sp_min_inliers.setValue(int(st.tracking.min_inliers))
            self.sp_detect_scale.setValue(float(st.tracking.detect_scale))
            self.sp_ransac.setValue(float(st.tracking.ransac_threshold))
            self.sp_lost.setValue(int(st.tracking.lost_patience))
            self.sp_cycle_timeout.setValue(float(st.policy.cycle_timeout_s))
            self.ck_record_clip.setChecked(bool(st.policy.record_clip))
            self.sp_clip_pre.setValue(float(st.policy.clip_pre_s))
            self.sp_clip_post.setValue(float(st.policy.clip_post_s))
            self.ck_stop_line.setChecked(bool(st.policy.stop_line_on_ng))
            self._fill_bindings(st)
            self._fill_cam_list()
            self._on_source_changed()
        finally:
            self._loading = False

    def _fill_bindings(self, st: Station) -> None:
        self.cb_calib.blockSignals(True)
        self.cb_recipe.blockSignals(True)
        self.cb_calib.clear()
        self.cb_recipe.clear()
        for calib in self.store.list_calibrations():
            self.cb_calib.addItem(f"{calib.id}  {calib.name}", calib.id)
        for recipe in self.store.list_recipes(include_archived=False):
            self.cb_recipe.addItem(f"{recipe.id}  {recipe.name} v{recipe.version}",
                                   recipe.id)
        for combo, value in ((self.cb_calib, st.calibration_id),
                             (self.cb_recipe, st.recipe_id)):
            idx = combo.findData(value)
            if idx < 0 and value:
                combo.addItem(f"{value}（缺失）", value)
                idx = combo.findData(value)
            combo.setCurrentIndex(max(0, idx))
        self.cb_calib.blockSignals(False)
        self.cb_recipe.blockSignals(False)
        self._set_enabled(True)

    # ------------------------------------------------------------ 相机列表
    def _calib_for_current(self):
        cid = ""
        if hasattr(self, "cb_calib"):
            cid = str(self.cb_calib.currentData() or "")
        if not cid and self._current is not None:
            cid = str(self._current.calibration_id or "")
        return self.store.load_calibration(cid) if cid else None

    def _camera_view_status(self, cam) -> str:
        cal = self._calib_for_current()
        if cal is None:
            return "标定缺失"
        return "标定✓" if cal.view(cam.id) is not None else "标定缺失"

    def _fill_cam_list(self, select: int | None = None) -> None:
        if not hasattr(self, "cam_list"):
            return
        self.cam_list.blockSignals(True)
        self.cam_list.clear()
        for i, cam in enumerate(self._cameras):
            role = {"primary": "主视角", "detail": "细节", "overview": "全景"}.get(
                str(cam.role), str(cam.role))
            flags = "必需" if cam.required else "可选"
            if not cam.enabled:
                flags = "停用"
            item = QListWidgetItem(
                f"{cam.id}  {cam.name} · {role} · {flags} · "
                f"{self._camera_view_status(cam)}")
            serial_tip = (f"海康 {cam.hik_serial}" if cam.source == "hik"
                          else f"#{cam.device_index if cam.source == 'device' else ''}")
            item.setToolTip(f"{cam.id} / {cam.name} · {cam.source} {serial_tip}")
            self.cam_list.addItem(item)
        self.cam_list.blockSignals(False)
        if not self._cameras:
            self._cam_idx = -1
            return
        if select is None:
            select = next((i for i, c in enumerate(self._cameras)
                           if str(c.role) == "primary" and c.enabled), 0)
        select = max(0, min(int(select), len(self._cameras) - 1))
        self._cam_idx = select
        self.cam_list.blockSignals(True)
        self.cam_list.setCurrentRow(select)
        self.cam_list.blockSignals(False)
        was_loading = self._loading
        self._loading = True
        try:
            self._load_camera_form(self._cameras[select])
        finally:
            self._loading = was_loading

    def _on_cam_selected(self, row: int) -> None:
        if self._loading or row < 0 or row >= len(self._cameras):
            return
        if 0 <= self._cam_idx < len(self._cameras):
            self._store_cam_form()
        self._cam_idx = int(row)
        self._loading = True
        try:
            self._load_camera_form(self._cameras[row])
        finally:
            self._loading = False
        self._mark_dirty()

    def _sync_res_preset(self) -> None:
        """按当前宽高选中对应预设；没有匹配项时显示“自定义”。"""
        size = (int(self.sp_width.value()), int(self.sp_height.value()))
        idx = self.cb_res_preset.count() - 1
        for i in range(self.cb_res_preset.count() - 1):
            data = self.cb_res_preset.itemData(i)
            if data is not None and tuple(data) == size:
                idx = i
                break
        if self.cb_res_preset.currentIndex() != idx:
            self.cb_res_preset.blockSignals(True)
            self.cb_res_preset.setCurrentIndex(idx)
            self.cb_res_preset.blockSignals(False)

    def _on_res_preset_changed(self, idx: int) -> None:
        data = self.cb_res_preset.itemData(idx)
        if data is None:
            return
        w, h = int(data[0]), int(data[1])
        if (self.sp_width.value(), self.sp_height.value()) == (w, h):
            return
        for spin, value in ((self.sp_width, w), (self.sp_height, h)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self._mark_dirty()

    def _on_res_spin_changed(self, *_args) -> None:
        self._sync_res_preset()
        self._mark_dirty()

    def _sync_fps_preset(self) -> None:
        """按当前帧率选中对应预设；没有匹配项时显示“自定义”。"""
        cur = float(self.sp_fps.value())
        idx = self.cb_fps_preset.count() - 1
        for i in range(self.cb_fps_preset.count() - 1):
            data = self.cb_fps_preset.itemData(i)
            if data is not None and abs(cur - float(data)) < 1e-6:
                idx = i
                break
        if self.cb_fps_preset.currentIndex() != idx:
            self.cb_fps_preset.blockSignals(True)
            self.cb_fps_preset.setCurrentIndex(idx)
            self.cb_fps_preset.blockSignals(False)

    def _on_fps_preset_changed(self, idx: int) -> None:
        data = self.cb_fps_preset.itemData(idx)
        if data is None:
            return
        value = float(data)
        if abs(float(self.sp_fps.value()) - value) < 1e-6:
            return
        self.sp_fps.blockSignals(True)
        self.sp_fps.setValue(value)
        self.sp_fps.blockSignals(False)
        self._mark_dirty()

    def _on_fps_spin_changed(self, *_args) -> None:
        self._sync_fps_preset()
        self._mark_dirty()

    def _load_camera_form(self, cam) -> None:
        idx = self.cb_source.findData(str(cam.source))
        self.cb_source.setCurrentIndex(max(0, idx))
        self.cb_mono.setCurrentIndex(1 if bool(getattr(cam, "mono", False)) else 0)
        self.ed_cam_id.setText(str(cam.id))
        self.ed_cam_name.setText(str(cam.name))
        self.ck_cam_enabled.setChecked(bool(cam.enabled))
        self.ck_cam_required.setChecked(bool(cam.required))
        ridx = self.cb_cam_role.findData(str(cam.role))
        self.cb_cam_role.setCurrentIndex(max(0, ridx))
        self.cb_backend.setCurrentIndex(max(
            0, self.cb_backend.findData(str(getattr(cam, "backend", "auto")))))
        fourcc = str(getattr(cam, "fourcc", "") or "")
        fidx = self.cb_fourcc.findData(fourcc)
        if fidx >= 0:
            self.cb_fourcc.setCurrentIndex(fidx)
        else:
            self.cb_fourcc.setEditText(fourcc)
        self.sp_buffer.setValue(max(1, int(getattr(cam, "buffer_size", 1) or 1)))
        self.ed_file.setText(str(cam.fallback_file))
        self.sp_device.setValue(int(cam.device_index))
        self.ed_rtsp.setText(str(cam.rtsp))
        self.sp_width.setValue(int(cam.width))
        self.sp_height.setValue(int(cam.height))
        self._sync_res_preset()
        self.sp_fps.setValue(float(cam.fps))
        self._sync_fps_preset()
        self.ck_lock_exp.setChecked(bool(cam.lock_exposure))
        self.sp_exposure.setValue(float(cam.exposure))
        self.ck_lock_wb.setChecked(bool(cam.lock_white_balance))
        serial = str(getattr(cam, "hik_serial", "") or "")
        self.cb_hik_dev.blockSignals(True)
        idx_hik = self.cb_hik_dev.findData(serial) if serial else -1
        if serial and idx_hik < 0:
            self.cb_hik_dev.addItem(serial, serial)
            idx_hik = self.cb_hik_dev.count() - 1
        if idx_hik >= 0:
            self.cb_hik_dev.setCurrentIndex(idx_hik)
        else:
            self.cb_hik_dev.setCurrentIndex(-1)
        self.cb_hik_dev.blockSignals(False)
        self.sp_exposure_us.setValue(float(getattr(cam, "exposure_us", 8000.0) or 0.0))
        self.sp_gain_db.setValue(float(getattr(cam, "gain_db", 0.0) or 0.0))
        self.sp_color_r.setValue(float(getattr(cam, "color_r_gain", 1.0) or 1.0))
        self.sp_color_g.setValue(float(getattr(cam, "color_g_gain", 1.0) or 1.0))
        self.sp_color_b.setValue(float(getattr(cam, "color_b_gain", 1.0) or 1.0))
        tid = self.cb_trigger.findData(
            str(getattr(cam, "trigger_mode", "continuous") or "continuous"))
        self.cb_trigger.setCurrentIndex(max(0, tid))
        self._on_source_changed()
        self.lbl_marker.setText(self._marker_summary(cam))
        self._update_calib_view_label()

    @staticmethod
    def _marker_summary(cam) -> str:
        m = dict(getattr(cam, "marker", {}) or {})
        if (not m
                or not bool(m.get("enable", m.get("enabled", False)))
                or str(m.get("role") or "shadow").lower() == "off"):
            return "标记定位：关闭（点右侧按钮配置）"
        pose = str(m.get("pose") or "single").lower()
        if pose == "board":
            name = Path(str(m.get("board_file") or "")).name or "(未选)"
            what = f"Board {name}"
        else:
            what = (f"ID {int(m.get('id') or 0)} / "
                    f"{float(m.get('edge_mm') or 0):g}mm")
        intr = str(getattr(cam, "intrinsics", "") or "")
        return (f"标记定位：{m.get('role', 'shadow')} · {pose} · {what}"
                + (f" · 内参 {Path(intr).name}" if intr else " · 近似内参"))

    def _open_marker_dialog(self) -> None:
        if not (0 <= self._cam_idx < len(self._cameras)):
            return
        cam = self._store_cam_form()
        if cam is None:
            return
        dlg = MarkerDialog(cam, self)
        if dlg.exec() == QDialog.Accepted:
            self._load_camera_form(cam)
            self._mark_dirty()

    def _store_cam_form(self):
        if not (0 <= self._cam_idx < len(self._cameras)):
            return None
        cam = self._cameras[self._cam_idx]
        cam.id = self.ed_cam_id.text().strip() or f"CAM{self._cam_idx + 1}"
        cam.name = self.ed_cam_name.text().strip() or cam.id
        cam.enabled = bool(self.ck_cam_enabled.isChecked())
        cam.required = bool(self.ck_cam_required.isChecked())
        cam.role = str(self.cb_cam_role.currentData() or "detail")
        cam.backend = str(self.cb_backend.currentData() or "auto")
        cam.fourcc = str(self.cb_fourcc.currentText() or "").strip()
        if cam.fourcc == "相机默认":
            cam.fourcc = ""
        cam.buffer_size = int(self.sp_buffer.value())
        cam.source = str(self.cb_source.currentData() or "file")
        cam.mono = bool(self.cb_mono.currentData())
        cam.fallback_file = self.ed_file.text().strip()
        cam.device_index = int(self.sp_device.value())
        cam.rtsp = self.ed_rtsp.text().strip()
        cam.width = int(self.sp_width.value())
        cam.height = int(self.sp_height.value())
        cam.fps = float(self.sp_fps.value())
        cam.lock_exposure = bool(self.ck_lock_exp.isChecked())
        cam.exposure = float(self.sp_exposure.value())
        cam.lock_white_balance = bool(self.ck_lock_wb.isChecked())
        cam.hik_serial = str(self.cb_hik_dev.currentData() or "").strip()
        cam.exposure_us = float(self.sp_exposure_us.value())
        cam.gain_db = float(self.sp_gain_db.value())
        cam.color_r_gain = float(self.sp_color_r.value())
        cam.color_g_gain = float(self.sp_color_g.value())
        cam.color_b_gain = float(self.sp_color_b.value())
        cam.trigger_mode = str(self.cb_trigger.currentData() or "continuous")
        return cam

    def _unique_cam_id(self) -> str:
        used = {str(c.id) for c in self._cameras}
        n = 1
        while f"CAM{n}" in used:
            n += 1
        return f"CAM{n}"

    def _add_camera(self) -> None:
        self._store_cam_form()
        base = (copy.deepcopy(self._cameras[self._cam_idx])
                if 0 <= self._cam_idx < len(self._cameras) else CameraConfig())
        base.id = self._unique_cam_id()
        base.name = f"视角 {base.id}"
        base.role = "detail"
        base.enabled = True
        base.required = False
        self._cameras.append(base)
        self._fill_cam_list(select=len(self._cameras) - 1)
        self._mark_dirty()

    def _clone_camera(self) -> None:
        if not (0 <= self._cam_idx < len(self._cameras)):
            return
        self._store_cam_form()
        base = copy.deepcopy(self._cameras[self._cam_idx])
        base.id = self._unique_cam_id()
        base.name = f"{base.name} 副本"
        base.role = "detail"
        base.enabled = True
        base.required = False
        self._cameras.append(base)
        self._fill_cam_list(select=len(self._cameras) - 1)
        self._mark_dirty()

    def _delete_camera(self) -> None:
        if len(self._cameras) <= 1:
            QMessageBox.warning(self, "删除视角", "至少保留一路相机。")
            return
        if not (0 <= self._cam_idx < len(self._cameras)):
            return
        cam = self._cameras.pop(self._cam_idx)
        if not any(str(c.role) == "primary" and c.enabled for c in self._cameras):
            self._cameras[0].role = "primary"
        self._fill_cam_list(select=min(self._cam_idx, len(self._cameras) - 1))
        self._mark_dirty()
        self.status.setText(f"已删除视角 {cam.id}（保存后生效）")

    def _move_camera(self, delta: int) -> None:
        if not (0 <= self._cam_idx < len(self._cameras)):
            return
        j = self._cam_idx + int(delta)
        if not (0 <= j < len(self._cameras)):
            return
        self._store_cam_form()
        self._cameras[self._cam_idx], self._cameras[j] = (
            self._cameras[j], self._cameras[self._cam_idx])
        self._fill_cam_list(select=j)
        self._mark_dirty()

    def _update_calib_view_label(self, *_args) -> None:
        if not hasattr(self, "lb_calib_view") or not hasattr(self, "cb_calib"):
            return
        btn = getattr(self, "btn_roi_redrawn", None)
        if btn is not None:
            btn.setEnabled(False)
        if self._loading and 0 <= self._cam_idx < len(self._cameras):
            cam = self._cameras[self._cam_idx]
        else:
            cam = self._store_cam_form()
        if cam is None:
            self.lb_calib_view.setText("—")
            return
        cal = self._calib_for_current()
        if cal is None:
            self.lb_calib_view.setText(f"标定文件缺失；视角 {cam.id} 无法运行")
            return
        view = cal.view(cam.id)
        if view is None:
            self.lb_calib_view.setText(
                f"标定 {cal.id} 里没有视角 {cam.id}；请点「抓取参考帧」或到配置台新建视角")
        else:
            ref = str(getattr(view, "reference_image", "") or "")
            text = (f"标定 {cal.id} · 视角 {cam.id} 已配置"
                    + (f" · 参考帧 {Path(ref).name}" if ref else " · 无参考帧图片"))
            copied = [g for g in view.groups if getattr(g, "copied_from", "")]
            if copied:
                sources = sorted({g.copied_from for g in copied})
                text += (f"\n{len(copied)} 组检测区域继承自 {'、'.join(sources)}，"
                         f"需按本视角重画；确认后点「检测区域已重画」")
                if btn is not None:
                    btn.setEnabled(True)
            self.lb_calib_view.setText(text)

    def _mark_roi_redrawn(self) -> None:
        """显式确认：当前视角的检测区域已按本相机重画，清除继承标记。"""
        st = self._collect()
        if st is None or not (0 <= self._cam_idx < len(self._cameras)):
            return
        cam = self._cameras[self._cam_idx]
        calib_id = str(self.cb_calib.currentData() or st.calibration_id or "")
        cal = self.store.load_calibration(calib_id) if calib_id else None
        view = cal.view(cam.id) if cal is not None else None
        if view is None:
            QMessageBox.warning(self, "检测区域已重画",
                                f"标定 {calib_id} 里没有视角 {cam.id}。")
            return
        copied = [g for g in view.groups if getattr(g, "copied_from", "")]
        if not copied:
            QMessageBox.information(self, "检测区域已重画",
                                    "当前视角没有继承来的检测区域。")
            return
        if QMessageBox.question(
                self, "检测区域已重画",
                f"把视角 {cam.id} 的 {len(copied)} 组检测区域标记为已按本视角重画？\n"
                "预检里的“继承自…需重画”警告会清除。",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No) != QMessageBox.Yes:
            return
        for group in view.groups:
            group.copied_from = ""
        try:
            self.store.save_calibration(cal)
        except OSError as exc:
            QMessageBox.critical(self, "检测区域已重画", f"写入失败：{exc}")
            return
        self._update_calib_view_label()
        self.status.setText(f"已标记视角 {cam.id} 的检测区域为已重画")

    def _set_enabled(self, value: bool) -> None:
        for widget in (self.tabs, self.btn_save, self.btn_apply):
            widget.setEnabled(value)
        for name in ("克隆", "导出", "删除"):
            btn = self._toolbar_buttons.get(name)
            if btn is not None:
                btn.setEnabled(bool(value and self._current is not None))

    def _collect(self) -> Station | None:
        if self._current is None:
            return None
        self._store_cam_form()
        st = station_from_dict(asdict(self._current))
        st.name = self.ed_name.text().strip() or st.id
        st.line = self.ed_line.text().strip()
        st.segment = self.ed_segment.text().strip()
        st.cameras = copy.deepcopy(self._cameras)
        st.sync_primary_camera()
        st.tracking.scale = float(self.sp_scale.value())
        st.tracking.model = str(self.cb_model.currentData() or "similarity")
        st.tracking.n_features = int(self.sp_features.value())
        st.tracking.min_inliers = int(self.sp_min_inliers.value())
        st.tracking.detect_scale = float(self.sp_detect_scale.value())
        st.tracking.ransac_threshold = float(self.sp_ransac.value())
        st.tracking.lost_patience = int(self.sp_lost.value())
        st.calibration_id = str(self.cb_calib.currentData() or "")
        st.recipe_id = str(self.cb_recipe.currentData() or "")
        st.policy.cycle_timeout_s = float(self.sp_cycle_timeout.value())
        st.policy.record_clip = bool(self.ck_record_clip.isChecked())
        st.policy.clip_pre_s = float(self.sp_clip_pre.value())
        st.policy.clip_post_s = float(self.sp_clip_post.value())
        st.policy.stop_line_on_ng = bool(self.ck_stop_line.isChecked())
        return st

    def _save(self, apply: bool = False, *, quiet_warnings: bool = False) -> bool:
        st = self._collect()
        if st is None:
            return False
        if not ID_RE.match(st.id):
            QMessageBox.warning(self, "保存工位", "工位 ID 只能包含字母、数字、_ 和 -，长度 2~24。")
            return False
        calib = self.store.load_calibration(st.calibration_id)
        recipe = self.store.load_recipe(st.recipe_id)
        issues = validate_station(st, calib, recipe)
        errors = [i for i in issues if i.level == "error"]
        if errors:
            QMessageBox.warning(self, "保存工位",
                                "配置存在错误，先修正：\n\n" +
                                "\n".join(str(i) for i in errors[:10]))
            return False
        warns = [i for i in issues if i.level != "error"]
        if warns and not quiet_warnings:
            text = ("配置还有提示项，保存前请复核：\n\n"
                    + "\n".join(str(i) for i in warns[:8]))
            if len(warns) > 8:
                text += f"\n… 另有 {len(warns) - 8} 条"
            text += "\n\n仍要保存吗？"
            if QMessageBox.question(
                    self, "保存工位", text,
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No) != QMessageBox.Yes:
                return False
        try:
            self.store.save_station(st)
            self.store.mark_clean()
        except OSError as exc:
            QMessageBox.critical(self, "保存工位", f"写入失败：{exc}")
            return False
        self._current = station_from_dict(asdict(st))
        self._dirty = False
        self.refresh_stations(select_id=st.id)
        self.stationsChanged.emit(st.id)
        if self.events is not None:
            self.events.info(f"工位已保存 {st.id} / {st.name}", source="CONFIG",
                             kind="station_saved", station=st.id)
        self.status.setText(f"已保存 {st.id}；"
                            + ("正在应用…" if apply else "点「保存并应用」可切到该工位"))
        if apply:
            self.stationApplied.emit(st.id)
        return True

    # ------------------------------------------------------------ 新建/克隆/导入/导出/删除
    def _ask_id(self, title: str, default: str = "") -> str:
        text, ok = QInputDialog.getText(self, title, "工位 ID：", text=default)
        if not ok:
            return ""
        text = text.strip()
        if not ID_RE.match(text):
            QMessageBox.warning(self, title, "工位 ID 只能包含字母、数字、_ 和 -，长度 2~24。")
            return ""
        if self.store.load_station(text) is not None:
            QMessageBox.warning(self, title, f"工位 {text} 已存在。")
            return ""
        return text

    def _new_station(self) -> None:
        if self._dirty and not self._maybe_discard():
            return
        sid = self._ask_id("新建工位", self._next_id())
        if not sid:
            return
        name, ok = QInputDialog.getText(self, "新建工位", "名称：", text=f"工位 {sid}")
        if not ok:
            return
        base = self._collect() if self._current is not None else Station()
        st = station_from_dict(asdict(base))
        st.id = sid
        st.name = name.strip() or f"工位 {sid}"
        self.store.save_station(st)
        self.store.mark_clean()
        self.refresh_stations(select_id=sid)
        self.stationsChanged.emit(sid)
        self.status.setText(f"已新建 {sid}")

    def _next_id(self) -> str:
        used = {st.id for st in self.store.list_stations()}
        for i in range(1, 1000):
            candidate = f"ST{i:02d}"
            if candidate not in used:
                return candidate
        return "ST99"

    def _clone_station(self) -> None:
        if self._current is None:
            return
        if self._dirty and not self._maybe_discard():
            return
        sid = self._ask_id("克隆工位", self._next_id())
        if not sid:
            return
        st = self.store.duplicate_station(self._current.id, sid)
        if st is None:
            QMessageBox.warning(self, "克隆工位", "克隆失败，ID 可能已存在。")
            return
        # duplicate_station 直接写盘，补 mark_clean，避免热重载把克隆当成
        # 外部变更而停掉正在运行的检测。
        self.store.mark_clean()
        self.refresh_stations(select_id=sid)
        self.stationsChanged.emit(sid)
        self.status.setText(f"已从 {self._current.id} 克隆出 {sid}")

    def _import_station(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入工位配置", "",
                                              "JSON (*.json)")
        if not path:
            return
        if self._dirty and not self._maybe_discard():
            return
        try:
            data = read_json(path)
            st = station_from_dict(data)
        except Exception as exc:
            QMessageBox.critical(self, "导入工位", f"文件不是有效工位配置：{exc}")
            return
        if not ID_RE.match(st.id):
            QMessageBox.warning(self, "导入工位", "工位 ID 不合法。")
            return
        if self.store.load_station(st.id) is not None:
            reply = QMessageBox.question(
                self, "导入工位", f"工位 {st.id} 已存在，覆盖吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply != QMessageBox.Yes:
                return
        calib = self.store.load_calibration(st.calibration_id)
        recipe = self.store.load_recipe(st.recipe_id)
        issues = validate_station(st, calib, recipe)
        errors = [i for i in issues if i.level == "error"]
        if errors:
            QMessageBox.warning(self, "导入工位",
                                "配置存在错误，未导入：\n\n" +
                                "\n".join(str(i) for i in errors[:8]))
            return
        warns = [i for i in issues if i.level != "error"]
        if warns:
            text = ("导入的配置还有提示项：\n\n"
                    + "\n".join(str(i) for i in warns[:8]))
            if len(warns) > 8:
                text += f"\n… 另有 {len(warns) - 8} 条"
            text += "\n\n仍要导入吗？"
            if QMessageBox.question(
                    self, "导入工位", text,
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No) != QMessageBox.Yes:
                return
        self.store.save_station(st)
        self.store.mark_clean()
        self.refresh_stations(select_id=st.id)
        self.stationsChanged.emit(st.id)
        self.status.setText(f"已导入 {st.id}")

    def _export_station(self) -> None:
        if self._current is None:
            return
        st = self._collect()
        if st is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出工位配置", f"{st.id}.json", "JSON (*.json)")
        if not path:
            return
        try:
            write_json(path, {"schema": st.schema, **asdict(st)})
        except OSError as exc:
            QMessageBox.critical(self, "导出工位", f"写入失败：{exc}")
            return
        self.status.setText(f"已导出 {path}")

    def _delete_station(self) -> None:
        if self._current is None:
            return
        if self._dirty and not self._maybe_discard():
            return
        st = self._current
        stations = self.store.list_stations()
        if len(stations) <= 1:
            QMessageBox.warning(self, "删除工位", "至少要保留一个工位。")
            return
        default = str((self.app_cfg_getter().get("live") or {}).get("default_station") or "")
        if default and default == st.id:
            QMessageBox.warning(self, "删除工位",
                                f"{st.id} 是默认工位。请先在「设置」里改默认工位。")
            return
        refs = self.store.recipes_using_station(st.id)
        if refs:
            QMessageBox.warning(self, "删除工位",
                                f"{st.id} 仍被配方引用：{', '.join(refs)}。\n"
                                "请先在配方页解除适用工位绑定。")
            return
        reply = QMessageBox.question(
            self, "删除工位",
            f"确定删除 {st.id} / {st.name}？\n"
            "配置会被删除，不会自动保留 .bak；如要留档请先点「导出」。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes:
            return
        if self.store.delete_station(st.id):
            self._current = None
            self._dirty = False
            self.refresh_stations()
            self.status.setText(f"已删除 {st.id}")
            self.stationsChanged.emit(st.id)
        else:
            QMessageBox.warning(self, "删除工位", "删除失败，文件可能被占用。")

    # ------------------------------------------------------------ 相机测试
    def _on_source_changed(self, *_args) -> None:
        src = str(self.cb_source.currentData() or "file")
        is_hik = src == "hik"
        self.ed_file.setEnabled(src == "file")
        self.btn_browse.setEnabled(src == "file")
        self.sp_device.setEnabled(src == "device")
        self.ed_rtsp.setEnabled(src == "rtsp")
        self.cb_hik_dev.setEnabled(is_hik)
        self.btn_hik_scan.setEnabled(is_hik and not self.jobs.busy)
        self.sp_exposure_us.setEnabled(is_hik)
        self.sp_gain_db.setEnabled(is_hik)
        for spin in (self.sp_color_r, self.sp_color_g, self.sp_color_b):
            spin.setEnabled(is_hik)
        self.cb_trigger.setEnabled(is_hik)
        self.btn_live_preview.setEnabled(is_hik)
        self.sp_exposure.setEnabled(not is_hik)
        self.cb_backend.setEnabled(not is_hik)
        self.cb_fourcc.setEnabled(not is_hik)
        if not self._loading:
            self._mark_dirty()

    def _scan_hik(self) -> None:
        if self.jobs.busy:
            self.status.setText("已有探测任务在跑")
            return
        from scope.hik_capture import scan_hik_devices
        self.btn_hik_scan.setEnabled(False)
        self.status.setText("正在扫描海康相机…")
        self.jobs.start("hikscan", lambda _ctx: scan_hik_devices())

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频 (*.mp4 *.avi *.mov *.mkv *.webm);;所有文件 (*)")
        if path:
            self.ed_file.setText(path)

    def _probe_source(self) -> None:
        st = self._collect()
        if st is None:
            return
        cam = (self._cameras[self._cam_idx]
               if 0 <= self._cam_idx < len(self._cameras) else st.camera)
        src = str(cam.source)
        if self.jobs.busy:
            self.status.setText("已有探测任务在跑")
            return
        if src == "file":
            path = cam.fallback_file
            fn = lambda _ctx: probe_file(path)
        elif src == "device":
            index = int(cam.device_index)
            settings = asdict(cam)
            fn = lambda _ctx: probe_camera(index, settings)
        elif src == "hik":
            from scope.hik_capture import probe_hik
            settings = asdict(cam)
            fn = lambda _ctx: probe_hik(settings)
        else:
            url = cam.rtsp
            fn = lambda _ctx: probe_stream(url)
        self.btn_probe.setEnabled(False)
        self.status.setText(f"正在探测视角 {cam.id} 的视频源…")
        self.jobs.start("probe", fn)

    def _grab_preview(self) -> None:
        st = self._collect()
        if st is None:
            return
        cam = (self._cameras[self._cam_idx]
               if 0 <= self._cam_idx < len(self._cameras) else st.camera)
        if self.jobs.busy:
            self.status.setText("已有探测任务在跑")
            return
        src = str(cam.source)
        self.btn_preview.setEnabled(False)
        self.status.setText(f"正在抓取视角 {cam.id} 的预览帧…")
        if src == "hik":
            from scope.hik_capture import grab_hik_frame
            settings = asdict(cam)
            self.jobs.start("preview", lambda _ctx: grab_hik_frame(settings))
            return
        source = (cam.fallback_file if src == "file" else
                  cam.device_index if src == "device" else cam.rtsp)
        is_cam = src in ("device", "rtsp")
        self.jobs.start("preview", lambda _ctx: grab_frame(source, is_cam))

    def _open_live_preview(self) -> None:
        st = self._collect()
        if st is None or not (0 <= self._cam_idx < len(self._cameras)):
            return
        cam = self._cameras[self._cam_idx]
        if self.jobs.busy:
            self.status.setText("已有探测任务在跑")
            return
        if str(cam.source) != "hik":
            QMessageBox.information(
                self, "实时预览",
                "实时预览目前只支持海康工业相机；其他视频源请用「抓一帧预览」。")
            return
        if not str(getattr(cam, "hik_serial", "") or "").strip():
            QMessageBox.warning(self, "实时预览", "请先扫描海康相机并选择序列号。")
            return
        from ..dialogs.camera_preview import CameraPreviewDialog
        label = f"{cam.id} · {cam.name}" if getattr(cam, "name", "") else cam.id
        dlg = CameraPreviewDialog(asdict(cam), camera_label=label, parent=self)
        if dlg.exec() != QDialog.Accepted:
            return
        vals = dlg.values() or {}
        if not vals:
            return
        cam.exposure_us = float(vals.get("exposure_us", cam.exposure_us))
        cam.gain_db = float(vals.get("gain_db", cam.gain_db))
        cam.lock_exposure = bool(vals.get("lock_exposure", True))
        cam.color_r_gain = float(vals.get("color_r_gain", cam.color_r_gain))
        cam.color_g_gain = float(vals.get("color_g_gain", cam.color_g_gain))
        cam.color_b_gain = float(vals.get("color_b_gain", cam.color_b_gain))
        if "fps" in vals:
            cam.fps = float(vals["fps"])
        self._loading = True
        try:
            self.sp_exposure_us.setValue(cam.exposure_us)
            self.sp_gain_db.setValue(cam.gain_db)
            self.ck_lock_exp.setChecked(cam.lock_exposure)
            self.sp_color_r.setValue(cam.color_r_gain)
            self.sp_color_g.setValue(cam.color_g_gain)
            self.sp_color_b.setValue(cam.color_b_gain)
            if "fps" in vals:
                self.sp_fps.setValue(cam.fps)
                self._sync_fps_preset()
        finally:
            self._loading = False
        self._mark_dirty()
        saved = self._save(apply=False, quiet_warnings=True)
        if saved:
            self.status.setText(
                f"已应用并保存预览参数：曝光 {cam.exposure_us:g} µs，"
                f"增益 {cam.gain_db:g} dB，"
                f"RGB {cam.color_r_gain:.2f}/{cam.color_g_gain:.2f}/"
                f"{cam.color_b_gain:.2f}")
        else:
            self.status.setText(
                f"预览参数已写入表单但保存失败：曝光 {cam.exposure_us:g} µs，"
                f"增益 {cam.gain_db:g} dB（请检查配置错误）")

    def _capture_reference(self) -> None:
        """抓当前相机的一帧，存为该视角的参考帧图片。"""
        st = self._collect()
        if st is None or not (0 <= self._cam_idx < len(self._cameras)):
            return
        cam = self._cameras[self._cam_idx]
        calib_id = str(self.cb_calib.currentData() or st.calibration_id or "")
        if not calib_id:
            QMessageBox.warning(self, "参考帧", "请先选择一个标定文件。")
            return
        if self.jobs.busy:
            self.status.setText("已有探测任务在跑")
            return
        src = str(cam.source)
        self.btn_ref_frame.setEnabled(False)
        self.status.setText(f"正在抓取视角 {cam.id} 的参考帧…")
        if src == "hik":
            from scope.hik_capture import grab_hik_frame
            settings = asdict(cam)
            self.jobs.start("ref", lambda _ctx: grab_hik_frame(settings))
            return
        source = (cam.fallback_file if src == "file" else
                  cam.device_index if src == "device" else cam.rtsp)
        is_cam = src in ("device", "rtsp")
        self.jobs.start("ref", lambda _ctx: grab_frame(source, is_cam))

    def _save_reference_frame(self, frame) -> None:
        if frame is None:
            self.status.setText("参考帧抓取失败：读不到画面")
            return
        st = self._collect()
        if st is None or not (0 <= self._cam_idx < len(self._cameras)):
            return
        cam = self._cameras[self._cam_idx]
        calib_id = str(self.cb_calib.currentData() or st.calibration_id or "")
        cal = self.store.load_calibration(calib_id) if calib_id else None
        if cal is None:
            QMessageBox.warning(self, "参考帧", f"标定 {calib_id} 不存在。")
            return
        view = cal.view(cam.id)
        if view is None:
            view = cal.add_view(cam.id, name=cam.name, copy_from=cal.view_ids()[0])
        folder = Path(self.store.calib_dir) / cal.id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{cam.id}_ref.png"
        ok, buf = cv2.imencode(".png", frame)
        if not ok:
            self.status.setText("参考帧编码失败")
            return
        path.write_bytes(buf.tobytes())
        view.reference_image = str(path)
        view.frame_size = (int(frame.shape[1]), int(frame.shape[0]))
        self.store.save_calibration(cal)
        self._update_calib_view_label()
        self._last_frame = frame
        image = bgr_to_qimage(frame)
        pix = image.scaled(self.preview.width() - 4, self.preview.height() - 4,
                           Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview.setPixmap(QPixmap.fromImage(pix))
        self.status.setText(
            f"已保存视角 {cam.id} 参考帧：{path}（{frame.shape[1]}×{frame.shape[0]}）")

    def _wire_jobs(self) -> None:
        self.jobs.finished.connect(self._on_job_finished)
        self.jobs.failed.connect(self._on_job_failed)
        self.jobs.log.connect(lambda _name, text: self.status.setText(text))

    def _on_job_finished(self, name: str, result) -> None:
        if name == "hikscan":
            self.btn_hik_scan.setEnabled(
                str(self.cb_source.currentData() or "") == "hik")
            devices = result or []
            keep = str(self.cb_hik_dev.currentData() or "")
            self.cb_hik_dev.blockSignals(True)
            self.cb_hik_dev.clear()
            for dev in devices:
                serial = str(dev.get("serial", "") or "")
                model = str(dev.get("model", "") or "")
                label = f"{serial} · {model}" if serial else f"(无序列号) · {model}"
                self.cb_hik_dev.addItem(label, serial)
            if keep:
                idx = self.cb_hik_dev.findData(keep)
                if idx < 0:
                    self.cb_hik_dev.addItem(keep, keep)
                    idx = self.cb_hik_dev.count() - 1
                self.cb_hik_dev.setCurrentIndex(idx)
            elif self.cb_hik_dev.count():
                self.cb_hik_dev.setCurrentIndex(0)
            self.cb_hik_dev.blockSignals(False)
            self.status.setText(
                f"发现 {len(devices)} 台海康相机" if devices
                else "未发现海康 USB3 相机（检查电源/USB3 线/MVS 驱动）")
            self._mark_dirty()
            return
        if name == "probe":
            self.btn_probe.setEnabled(True)
            if isinstance(result, dict) and result.get("ok"):
                notes = (result.get("camera") or {}).get("notes") or []
                self.status.setText(
                    f"源可用：{result.get('width')}×{result.get('height')} @ "
                    f"{float(result.get('fps') or 0):.1f}fps"
                    + ("；" + "；".join(notes) if notes else ""))
            else:
                error = (result or {}).get("error", "未知错误") if isinstance(result, dict) else "未知错误"
                self.status.setText(f"源不可用：{error}")
        elif name == "preview":
            self.btn_preview.setEnabled(True)
            if result is None:
                self.status.setText("预览抓帧失败")
                return
            if bool(self.cb_mono.currentData()):
                gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
                result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            self._last_frame = result
            image = bgr_to_qimage(result)
            pix = image.scaled(self.preview.width() - 4, self.preview.height() - 4,
                               Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview.setPixmap(QPixmap.fromImage(pix))
            self.status.setText(f"预览 {image.width()}×{image.height()}")
        elif name == "ref":
            self.btn_ref_frame.setEnabled(True)
            self._save_reference_frame(result)

    def _on_job_failed(self, name: str, message: str) -> None:
        self.btn_probe.setEnabled(True)
        self.btn_preview.setEnabled(True)
        if hasattr(self, "btn_ref_frame"):
            self.btn_ref_frame.setEnabled(True)
        if hasattr(self, "btn_hik_scan"):
            self.btn_hik_scan.setEnabled(
                str(self.cb_source.currentData() or "") == "hik")
        self.status.setText(f"{name} 失败：{message.splitlines()[0]}")

    # ------------------------------------------------------------ 绑定/脏状态
    def _on_binding_changed(self, *_args) -> None:
        self._refresh_binding()
        if not self._loading:
            self._mark_dirty()

    def _refresh_binding(self) -> None:
        if self._loading:
            return
        st = self._collect()
        if st is None:
            return
        calib = self.store.load_calibration(st.calibration_id)
        recipe = self.store.load_recipe(st.recipe_id)
        issues = validate_station(st, calib, recipe)
        if not issues:
            self.binding_info.setText("标定与配方均已绑定，校验通过。")
            self.binding_info.setStyleSheet(f"color:{theme.DONE};")
            return
        lines = [str(i) for i in issues[:5]]
        self.binding_info.setText("\n".join(lines))
        color = theme.PENDING if any(i.level == "error" for i in issues) else theme.WARN
        self.binding_info.setStyleSheet(f"color:{color};")

    def _mark_dirty(self, *_args) -> None:
        if self._loading or self._current is None:
            return
        self._dirty = True
        if not self.status.text().startswith("未保存"):
            self.status.setText("未保存修改 · " + self.status.text())

    def _maybe_discard(self) -> bool:
        if not self._dirty:
            return True
        reply = QMessageBox.question(
            self, "工位未保存", "当前工位有未保存修改，先保存吗？",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save)
        if reply == QMessageBox.Cancel:
            return False
        if reply == QMessageBox.Save:
            return self._save(apply=False)
        # 放弃修改：必须把表单恢复成磁盘版本，否则紧接着“新建/克隆”
        # 会通过 _collect() 把刚被放弃的内容带进新工位。
        return self._revert_to_disk()

    def _revert_to_disk(self) -> bool:
        """把当前工位表单恢复成磁盘上的已保存版本。"""
        if self._current is not None:
            fresh = self.store.load_station(self._current.id)
            if fresh is None:
                QMessageBox.warning(self, "工位未保存",
                                    f"读取 {self._current.id} 失败，无法放弃修改。")
                return False
            self._current = station_from_dict(asdict(fresh))
            self._dirty = False
            self._load_form(self._current)
            self.status.setText(f"已放弃未保存修改，恢复到 {fresh.id} 的已保存版本")
        else:
            self._dirty = False
        return True

    def save_pending(self) -> bool:
        """离开页面时保存工位；只落盘，不切换生产工位。"""
        return self._save(apply=False)

    def revert_pending(self) -> bool:
        return self._revert_to_disk()

    # ------------------------------------------------------------ 生命周期
    def on_show(self) -> None:
        if not self._dirty:
            self.refresh_stations(select_id=self._current.id if self._current else "")

    def on_config_changed(self) -> None:
        if self._dirty:
            self.status.setText("外部配置已变更；当前有未保存修改，保存前请核对。")
            return
        self.refresh_stations(select_id=self._current.id if self._current else "")

    def has_unsaved(self) -> bool:
        return bool(self._dirty)

    def confirm_discard(self) -> bool:
        return self._maybe_discard()

    def shutdown(self) -> None:
        self.jobs.shutdown()

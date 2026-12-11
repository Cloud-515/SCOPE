"""诊断与工具：视频探测、信号浏览、取色、跟踪/性能体检。

重活全部走 JobRunner（QThread），界面只更新进度；任何任务都不改配方/标定。
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QFrame, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QSpinBox, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from scope.config import ctor_kwargs
from scope.config.schema import param_specs
from scope.recording import ClipConfig, self_check

from .. import theme
from ..services.diagnostics import (export_diagnostics_zip, export_keyframes,
                                    grab_reference_frame, pipeline_bench,
                                    probe_video, sweep_param, tracking_check,
                                    weld_probe)
from ..services.jobs import JobRunner
from ..services.records import RecordStore
from ..widgets.charts import HBarChart, LineChart
from ..widgets.common import bgr_to_qimage
from .base import PageBase


class ClickableImage(QWidget):
    """等比缩放显示 QImage，并把点击映射回原图坐标。"""

    clicked = Signal(int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._image = QImage()
        self._rect = QRectF()
        self.setMinimumHeight(260)
        self.setStyleSheet(f"background:{theme.BG};border:1px solid {theme.LINE};")
        self.setCursor(Qt.CrossCursor)

    def set_image(self, image: QImage) -> None:
        self._image = image
        self.update()

    def paintEvent(self, event) -> None:                     # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.BG))
        if self._image.isNull():
            painter.setPen(QColor(theme.DIM))
            painter.drawText(self.rect(), Qt.AlignCenter,
                             "加载参考帧后，在画面上点击取色")
            return
        scaled = self._image.size().scaled(self.size(), Qt.KeepAspectRatio)
        x = (self.width() - scaled.width()) / 2
        y = (self.height() - scaled.height()) / 2
        self._rect = QRectF(x, y, scaled.width(), scaled.height())
        painter.drawImage(self._rect, self._image)

    def mousePressEvent(self, event) -> None:                # noqa: N802
        if self._image.isNull() or not self._rect.contains(event.position()):
            return
        px = (event.position().x() - self._rect.left()) / self._rect.width()
        py = (event.position().y() - self._rect.top()) / self._rect.height()
        self.clicked.emit(max(0, min(self._image.width() - 1, int(px * self._image.width()))),
                          max(0, min(self._image.height() - 1, int(py * self._image.height()))))


class DiagnosticsPage(PageBase):
    """左侧工具列表，右侧面板。"""

    def __init__(self, store, records: RecordStore, events, current_getter,
                 engine_running_getter=None, parent=None) -> None:
        super().__init__(parent)
        self.store = store
        self.records = records
        self.events = events
        self.current_getter = current_getter or (lambda: (None, None, None))
        self.engine_running = engine_running_getter or (lambda: False)
        self._rows: list[dict] = []
        self._columns: list[str] = []
        self._frame = None
        self._image = QImage()
        self.jobs = JobRunner(self)
        self._rec_check_done = False
        self._build_ui()
        self._wire_jobs()

    # ------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)
        body = QHBoxLayout()
        self.list = QListWidget()
        self.list.setFixedWidth(190)
        for text in ("视频探测与关键帧", "信号浏览器", "颜色/像素采样",
                     "跟踪/性能体检", "跟踪精度", "单参数扫描", "焊环检查",
                     "录像与存储自检"):
            self.list.addItem(text)
        self.list.currentRowChanged.connect(self._switch)
        body.addWidget(self.list)
        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_probe())
        self.stack.addWidget(self._build_signals())
        self.stack.addWidget(self._build_color())
        self.stack.addWidget(self._build_perf())
        self.stack.addWidget(self._build_tracking())
        self.stack.addWidget(self._build_sweep())
        self.stack.addWidget(self._build_weld())
        self.stack.addWidget(self._build_recording())
        body.addWidget(self.stack, 1)
        root.addLayout(body, 1)
        self.status = QLabel("诊断任务只读配置；长任务可取消，结果写入事件日志。")
        self.status.setProperty("role", "dim")
        row_status = QHBoxLayout()
        row_status.addWidget(self.status, 1)
        self.btn_export_all = QPushButton("导出全部诊断结果")
        self.btn_export_all.clicked.connect(self._export_all)
        row_status.addWidget(self.btn_export_all)
        self.btn_cancel_job = QPushButton("取消任务")
        self.btn_cancel_job.setEnabled(False)
        self.btn_cancel_job.clicked.connect(self.jobs.cancel)
        row_status.addWidget(self.btn_cancel_job)
        root.addLayout(row_status)
        self.list.setCurrentRow(0)

    def _page(self) -> tuple[QWidget, QFormLayout]:
        host = QWidget()
        v = QVBoxLayout(host)
        v.setContentsMargins(12, 8, 12, 8)
        v.setSpacing(8)
        form_host = QWidget()
        form = QFormLayout(form_host)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        v.addWidget(form_host)
        return host, form

    def _build_probe(self) -> QWidget:
        host, form = self._page()
        self.ed_probe_path = QLineEdit(self._default_video())
        btn_browse = QPushButton("浏览…")
        btn_browse.clicked.connect(lambda: self._browse(self.ed_probe_path))
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.ed_probe_path, 1)
        h.addWidget(btn_browse)
        form.addRow("视频", row)
        self.sp_probe_count = QSpinBox()
        self.sp_probe_count.setRange(1, 200)
        self.sp_probe_count.setValue(12)
        form.addRow("关键帧数", self.sp_probe_count)
        self.ed_probe_out = QLineEdit("frames/probe")
        form.addRow("输出目录", self.ed_probe_out)
        self.btn_probe = QPushButton("探测")
        self.btn_probe.setProperty("role", "primary")
        self.btn_probe.clicked.connect(self._run_probe)
        self.btn_keyframes = QPushButton("导出关键帧")
        self.btn_keyframes.clicked.connect(self._run_keyframes)
        row_btn = QWidget()
        hb = QHBoxLayout(row_btn)
        hb.setContentsMargins(0, 0, 0, 0)
        hb.addWidget(self.btn_probe)
        hb.addWidget(self.btn_keyframes)
        hb.addStretch(1)
        form.addRow("", row_btn)
        self.probe_info = QLabel("—")
        self.probe_info.setWordWrap(True)
        self.probe_info.setProperty("role", "bodySm")
        form.addRow("结果", self.probe_info)
        self.probe_image = ClickableImage()
        self.probe_image.setMinimumHeight(220)
        host.layout().addWidget(self.probe_image, 1)
        return host

    def _build_signals(self) -> QWidget:
        host, form = self._page()
        self.ed_sig_path = QLineEdit("")
        btn_browse = QPushButton("浏览…")
        btn_browse.clicked.connect(lambda: self._browse_csv(self.ed_sig_path))
        btn_latest = QPushButton("最新记录")
        btn_latest.clicked.connect(self._load_latest_record)
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.ed_sig_path, 1)
        h.addWidget(btn_browse)
        h.addWidget(btn_latest)
        form.addRow("信号 CSV", row)
        self.sig_channels = QListWidget()
        self.sig_channels.setMaximumHeight(110)
        self.sig_channels.itemChanged.connect(self._draw_signal_csv)
        form.addRow("通道", self.sig_channels)
        self.ck_normalize = QCheckBox("各通道归一化显示")
        self.ck_normalize.setChecked(True)
        self.ck_normalize.toggled.connect(self._draw_signal_csv)
        form.addRow("", self.ck_normalize)
        self.btn_load_sig = QPushButton("载入")
        self.btn_load_sig.clicked.connect(self._load_signal_csv)
        form.addRow("", self.btn_load_sig)
        self.sig_info = QLabel("选择记录信号 CSV 或任意含 t 列的 CSV")
        self.sig_info.setProperty("role", "dim")
        form.addRow("结果", self.sig_info)
        self.sig_chart = LineChart()
        host.layout().addWidget(self.sig_chart, 1)
        return host

    def _build_color(self) -> QWidget:
        host, form = self._page()
        self.ed_color_path = QLineEdit(self._default_video())
        btn_browse = QPushButton("浏览…")
        btn_browse.clicked.connect(lambda: self._browse(self.ed_color_path))
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.ed_color_path, 1)
        h.addWidget(btn_browse)
        form.addRow("视频", row)
        self.sp_color_time = QDoubleSpinBox()
        self.sp_color_time.setRange(0.0, 36000.0)
        self.sp_color_time.setDecimals(2)
        self.sp_color_time.setSuffix(" s")
        form.addRow("取帧时间", self.sp_color_time)
        self.btn_color_load = QPushButton("加载参考帧")
        self.btn_color_load.setProperty("role", "primary")
        self.btn_color_load.clicked.connect(self._run_color_frame)
        form.addRow("", self.btn_color_load)
        self.lb_bgr = QLabel("BGR —")
        self.lb_hsv = QLabel("HSV —")
        self.lb_bgr.setStyleSheet(f"font-family:{theme.MONO};font-size:15px;")
        self.lb_hsv.setStyleSheet(f"font-family:{theme.MONO};font-size:15px;")
        self.lb_xy = QLabel("坐标 —")
        self.lb_xy.setProperty("role", "dim")
        form.addRow("采样", self.lb_bgr)
        form.addRow("", self.lb_hsv)
        form.addRow("", self.lb_xy)
        self.btn_copy_color = QPushButton("复制 HSV")
        self.btn_copy_color.clicked.connect(self._copy_color)
        form.addRow("", self.btn_copy_color)
        self.color_image = ClickableImage()
        self.color_image.clicked.connect(self._on_pick)
        host.layout().addWidget(self.color_image, 1)
        return host

    def _build_perf(self) -> QWidget:
        host, form = self._page()
        self.ed_perf_video = QLineEdit(self._default_video())
        row_video = QWidget()
        h_video = QHBoxLayout(row_video)
        h_video.setContentsMargins(0, 0, 0, 0)
        btn_browse = QPushButton("浏览…")
        btn_browse.clicked.connect(lambda: self._browse(self.ed_perf_video))
        h_video.addWidget(self.ed_perf_video, 1)
        h_video.addWidget(btn_browse)
        form.addRow("视频", row_video)
        self.sp_perf_start = QDoubleSpinBox()
        self.sp_perf_start.setRange(0.0, 36000.0)
        self.sp_perf_start.setDecimals(2)
        self.sp_perf_start.setSuffix(" s")
        self.sp_perf_duration = QDoubleSpinBox()
        self.sp_perf_duration.setRange(1.0, 600.0)
        self.sp_perf_duration.setDecimals(1)
        self.sp_perf_duration.setValue(10.0)
        self.sp_perf_duration.setSuffix(" s")
        form.addRow("起始", self.sp_perf_start)
        form.addRow("时长", self.sp_perf_duration)
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        self.btn_perf_run = QPushButton("开始体检")
        self.btn_perf_run.setProperty("role", "primary")
        self.btn_perf_run.clicked.connect(self._run_perf)
        self.btn_perf_cancel = QPushButton("取消")
        self.btn_perf_cancel.setEnabled(False)
        self.btn_perf_cancel.clicked.connect(self.jobs.cancel)
        h.addWidget(self.btn_perf_run)
        h.addWidget(self.btn_perf_cancel)
        h.addStretch(1)
        form.addRow("", row)
        self.perf_bar = QProgressBar()
        self.perf_bar.setRange(0, 100)
        form.addRow("进度", self.perf_bar)
        self.perf_info = QLabel("使用当前工位/配方/标定跑一段正式流水线；"
                                "相机源体检与实时检测互斥。")
        self.perf_info.setWordWrap(True)
        self.perf_info.setProperty("role", "bodySm")
        form.addRow("结果", self.perf_info)
        note = QLabel("体检只读：不会保存配置、不会改阈值。结果包含跟踪/检测/绘制耗时、"
                      "失锁帧数与工步末态。")
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        form.addRow("", note)
        return host

    def _build_tracking(self) -> QWidget:
        host, form = self._page()
        self.ed_track_path = QLineEdit(self._default_video())
        btn_browse = QPushButton("浏览…")
        btn_browse.clicked.connect(lambda: self._browse(self.ed_track_path))
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.ed_track_path, 1)
        h.addWidget(btn_browse)
        form.addRow("视频", row)
        self.sp_track_start = QDoubleSpinBox()
        self.sp_track_start.setRange(0.0, 36000.0)
        self.sp_track_start.setDecimals(2)
        self.sp_track_start.setSuffix(" s")
        self.sp_track_duration = QDoubleSpinBox()
        self.sp_track_duration.setRange(1.0, 600.0)
        self.sp_track_duration.setDecimals(1)
        self.sp_track_duration.setValue(10.0)
        self.sp_track_duration.setSuffix(" s")
        form.addRow("起始", self.sp_track_start)
        form.addRow("时长", self.sp_track_duration)
        self.btn_track_run = QPushButton("开始跟踪精度检查")
        self.btn_track_run.setProperty("role", "primary")
        self.btn_track_run.clicked.connect(self._run_tracking)
        form.addRow("", self.btn_track_run)
        self.track_bar = QProgressBar()
        self.track_bar.setRange(0, 100)
        form.addRow("进度", self.track_bar)
        self.track_info = QLabel("使用当前工位的跟踪参数；与 ORB 直接估计比对角点误差。")
        self.track_info.setWordWrap(True)
        self.track_info.setProperty("role", "bodySm")
        form.addRow("结果", self.track_info)
        note = QLabel("精度检查只跑跟踪器，不跑检测器，适合排查漂移/失锁。")
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        form.addRow("", note)
        return host

    def _build_sweep(self) -> QWidget:
        host, form = self._page()
        self.ed_sweep_path = QLineEdit(self._default_video())
        btn_browse = QPushButton("浏览…")
        btn_browse.clicked.connect(lambda: self._browse(self.ed_sweep_path))
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.ed_sweep_path, 1)
        h.addWidget(btn_browse)
        form.addRow("视频", row)
        self.cb_sweep_step = QComboBox()
        self.cb_sweep_step.currentIndexChanged.connect(self._sweep_step_changed)
        self.cb_sweep_param = QComboBox()
        self.cb_sweep_param.currentIndexChanged.connect(self._sweep_param_changed)
        form.addRow("工步", self.cb_sweep_step)
        form.addRow("参数", self.cb_sweep_param)
        self.sp_sweep_min = QDoubleSpinBox()
        self.sp_sweep_min.setDecimals(4)
        self.sp_sweep_min.setRange(-1e6, 1e6)
        self.sp_sweep_max = QDoubleSpinBox()
        self.sp_sweep_max.setDecimals(4)
        self.sp_sweep_max.setRange(-1e6, 1e6)
        row_range = QWidget()
        hr = QHBoxLayout(row_range)
        hr.setContentsMargins(0, 0, 0, 0)
        hr.addWidget(self.sp_sweep_min)
        hr.addWidget(QLabel("→"))
        hr.addWidget(self.sp_sweep_max)
        hr.addStretch(1)
        form.addRow("范围", row_range)
        self.sp_sweep_steps = QSpinBox()
        self.sp_sweep_steps.setRange(2, 20)
        self.sp_sweep_steps.setValue(5)
        form.addRow("取值个数", self.sp_sweep_steps)
        self.sp_sweep_start = QDoubleSpinBox()
        self.sp_sweep_start.setRange(0.0, 36000.0)
        self.sp_sweep_start.setDecimals(2)
        self.sp_sweep_start.setSuffix(" s")
        self.sp_sweep_duration = QDoubleSpinBox()
        self.sp_sweep_duration.setRange(1.0, 120.0)
        self.sp_sweep_duration.setDecimals(1)
        self.sp_sweep_duration.setValue(6.0)
        self.sp_sweep_duration.setSuffix(" s")
        form.addRow("片段起始", self.sp_sweep_start)
        form.addRow("片段时长", self.sp_sweep_duration)
        self.btn_sweep_run = QPushButton("开始扫描")
        self.btn_sweep_run.setProperty("role", "primary")
        self.btn_sweep_run.clicked.connect(self._run_sweep)
        form.addRow("", self.btn_sweep_run)
        self.sweep_bar = QProgressBar()
        self.sweep_bar.setRange(0, 100)
        form.addRow("进度", self.sweep_bar)
        self.sweep_info = QLabel("逐值跑一段正式流水线，比较目标工步末态进度；不改配方。")
        self.sweep_info.setWordWrap(True)
        self.sweep_info.setProperty("role", "bodySm")
        form.addRow("结果", self.sweep_info)
        self.sweep_chart = HBarChart()
        host.layout().addWidget(self.sweep_chart, 1)
        note = QLabel("扫描会创建多个流水线，耗时随取值个数线性增加；"
                      "建议先用 4~8 秒短片段。")
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        host.layout().addWidget(note)
        return host

    def _build_weld(self) -> QWidget:
        host, form = self._page()
        self.ed_weld_path = QLineEdit(self._default_video())
        btn_browse = QPushButton("浏览…")
        btn_browse.clicked.connect(lambda: self._browse(self.ed_weld_path))
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.ed_weld_path, 1)
        h.addWidget(btn_browse)
        form.addRow("视频", row)
        self.sp_weld_start = QDoubleSpinBox()
        self.sp_weld_start.setRange(0.0, 36000.0)
        self.sp_weld_start.setDecimals(1)
        self.sp_weld_start.setSuffix(" s")
        self.sp_weld_end = QDoubleSpinBox()
        self.sp_weld_end.setRange(1.0, 36000.0)
        self.sp_weld_end.setDecimals(1)
        self.sp_weld_end.setValue(60.0)
        self.sp_weld_end.setSuffix(" s")
        form.addRow("起始", self.sp_weld_start)
        form.addRow("分析到", self.sp_weld_end)
        self.btn_weld_run = QPushButton("开始焊环检查")
        self.btn_weld_run.setProperty("role", "primary")
        self.btn_weld_run.clicked.connect(self._run_weld)
        form.addRow("", self.btn_weld_run)
        self.weld_bar = QProgressBar()
        self.weld_bar.setRange(0, 100)
        form.addRow("进度", self.weld_bar)
        self.weld_info = QLabel("逐环显示末态、首次标记时间、线/暗占比与接触/眩光。")
        self.weld_info.setWordWrap(True)
        self.weld_info.setProperty("role", "bodySm")
        form.addRow("结果", self.weld_info)
        self.weld_table = QTableWidget(0, 8)
        self.weld_table.setHorizontalHeaderLabels(
            ["环", "状态", "已标记", "首次标记", "线占比", "暗占比", "基线", "接触/眩光"])
        self.weld_table.verticalHeader().setVisible(False)
        self.weld_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.weld_table.setWordWrap(False)
        self.weld_table.verticalHeader().setDefaultSectionSize(26)
        self.weld_table.setColumnWidth(0, 70)
        self.weld_table.setColumnWidth(1, 70)
        self.weld_table.setColumnWidth(2, 58)
        self.weld_table.setColumnWidth(3, 78)
        self.weld_table.setColumnWidth(4, 70)
        self.weld_table.setColumnWidth(5, 70)
        self.weld_table.setColumnWidth(6, 100)
        self.weld_table.horizontalHeader().setStretchLastSection(True)
        host.layout().addWidget(self.weld_table, 1)
        row_export = QHBoxLayout()
        btn_export = QPushButton("导出逐环 CSV")
        btn_export.clicked.connect(self._export_weld_csv)
        row_export.addWidget(btn_export)
        row_export.addStretch(1)
        host.layout().addLayout(row_export)
        note = QLabel("从 0 开始才能得到真实基线/解锁过程；只分析后段时基线可能不完整。")
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        host.layout().addWidget(note)
        return host

    # ------------------------------------------------------------ 录像自检
    def _build_recording(self) -> QWidget:
        host, form = self._page()
        self.btn_rec_check = QPushButton("重新自检")
        self.btn_rec_check.setProperty("role", "primary")
        self.btn_rec_check.clicked.connect(self._run_recording_check)
        form.addRow("", self.btn_rec_check)
        self.rec_info = QPlainTextEdit()
        self.rec_info.setReadOnly(True)
        self.rec_info.setStyleSheet(
            f"font-family:{theme.MONO};font-size:11px;")
        self.rec_info.setMinimumHeight(320)
        form.addRow("结果", self.rec_info)
        note = QLabel(
            "自检只读：检测 PyAV/硬件编码器/OpenCV、录像目录写权限、磁盘空间、"
            "QtMultimedia 和上一次录像的实际编码器/编码耗时；不改配置。")
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        form.addRow("", note)
        return host

    def _run_recording_check(self) -> None:
        app_cfg = self.store.load_app()
        out = app_cfg.get("output") or {}
        clip_raw = out.get("clip") or {}
        clip = ClipConfig.from_dict(clip_raw)
        result = self_check(clip, self.records.root)
        try:
            import PySide6.QtMultimedia  # noqa: F401
            import PySide6.QtMultimediaWidgets  # noqa: F401
            qt_ok = True
        except Exception:
            qt_ok = False
        stats = self.records.storage_stats()
        est = self.records.estimate_clip(clip_raw, 60.0, 500)
        latest = ""
        try:
            rows = self.records.list_records(limit=1)
            if rows:
                data = self.records.get(str(rows[0].get("id"))) or {}
                latest = (
                    f"上次录像 {data.get('id')} · "
                    f"编码器 {data.get('video_encoder') or '—'} · "
                    f"编码 {float(data.get('video_encode_ms') or 0):.1f}ms/帧 · "
                    f"{data.get('video_frames') or 0} 帧 · "
                    f"{data.get('video_status') or '—'}")
        except Exception:
            latest = "上次录像：读取失败"
        lines = [
            f"编码器选择：{result.get('chosen') or '无'}",
            f"  PyAV {result.get('pyav')} · NVENC {result.get('nvenc')} · "
            f"QSV {result.get('qsv')} · libx264 {result.get('libx264')} · "
            f"OpenCV mp4v {result.get('opencv_mp4v')}",
            f"录像目录：{self.records.root}",
            f"  写入测试 {'通过' if result.get('write_ok') else '失败'}",
            f"磁盘：剩余 {result.get('free_gb', 0):.1f} GB / "
            f"总计 {result.get('disk_gb', 0):.1f} GB",
            f"当前占用：记录 {stats['records']} · 录像 {stats['videos']} · "
            f"{stats['used_gb']:.2f} GB",
            f"容量估算：约 {est['mb_per_cycle']:.1f} MB/件（60s）· "
            f"500 件/天约 {est['gb_per_day']:.2f} GB/天",
            f"QtMultimedia：{'可用' if qt_ok else '缺失（播放器会退回系统播放器）'}",
            latest or "上次录像：暂无记录",
        ]
        errors = result.get("errors") or []
        if errors:
            lines.append("错误：" + "；".join(errors))
        self.rec_info.setPlainText("\n".join(lines))
        self.events.info(
            f"录像自检：{result.get('chosen') or '无编码器'} · "
            f"写盘{'正常' if result.get('write_ok') else '失败'} · "
            f"剩余 {result.get('free_gb', 0):.1f} GB",
            source="DIAG", kind="recording_selfcheck")

    # ------------------------------------------------------------ 通用
    def _default_video(self) -> str:
        _station, _recipe, _calib = self.current_getter()
        if _station is not None and getattr(_station.camera, "source", "") == "file":
            return str(_station.camera.fallback_file)
        return "参考视频.mp4"

    @staticmethod
    def _browse(edit: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(
            edit, "选择视频", "", "视频 (*.mp4 *.avi *.mov *.mkv *.webm);;所有文件 (*)")
        if path:
            edit.setText(path)

    @staticmethod
    def _browse_csv(edit: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(edit, "选择 CSV", "", "CSV (*.csv)")
        if path:
            edit.setText(path)

    def _require_video(self, path: str, title: str = "视频") -> bool:
        if not path:
            QMessageBox.warning(self, title, "请先选择视频文件。")
            return False
        if not Path(path).is_file():
            QMessageBox.warning(self, title, f"视频不存在：{path}")
            return False
        return True

    def _switch(self, row: int) -> None:
        self.stack.setCurrentIndex(max(0, row))

    def _wire_jobs(self) -> None:
        self.jobs.started.connect(self._on_job_started)
        self.jobs.progress.connect(self._on_progress)
        self.jobs.log.connect(lambda _name, text: self.status.setText(text))
        self.jobs.finished.connect(self._on_job_finished)
        self.jobs.failed.connect(self._on_job_failed)

    def _on_job_started(self, name: str) -> None:
        self.btn_cancel_job.setEnabled(True)
        self.status.setText(f"{name} 运行中…")

    def _on_progress(self, name: str, pct: int, message: str) -> None:
        if name == "perf":
            self.perf_bar.setValue(pct)
        elif name == "tracking":
            self.track_bar.setValue(pct)
        elif name == "sweep":
            self.sweep_bar.setValue(pct)
        elif name == "weld":
            self.weld_bar.setValue(pct)
        self.status.setText(f"{name} {pct}% {message}")

    def _on_job_finished(self, name: str, result) -> None:
        self.btn_cancel_job.setEnabled(False)
        self.btn_export_all.setEnabled(True)
        if name == "export_all":
            if isinstance(result, dict) and result.get("ok"):
                self.status.setText(
                    f"诊断结果已导出：{result.get('path')} · "
                    f"{result.get('files', 0)} 个文件")
            else:
                self.status.setText(
                    f"诊断导出失败：{(result or {}).get('error', '未知错误')}")
            return
        if name == "probe":
            self.btn_probe.setEnabled(True)
            self.btn_keyframes.setEnabled(True)
            self._show_probe(result)
        elif name == "keyframes":
            self.btn_probe.setEnabled(True)
            self.btn_keyframes.setEnabled(True)
            if isinstance(result, dict) and result.get("ok"):
                self.probe_info.setText(
                    f"已导出 {len(result.get('saved') or [])} 张关键帧到 "
                    f"{result.get('out_dir')}")
            else:
                self.probe_info.setText(f"导出失败：{(result or {}).get('error', '')}")
        elif name == "color":
            self.btn_color_load.setEnabled(True)
            if result is None:
                self.status.setText("取帧失败")
                return
            self._frame = result
            self._image = bgr_to_qimage(result)
            self.color_image.set_image(self._image)
            self.status.setText(f"参考帧 {self._image.width()}×{self._image.height()}")
        elif name == "perf":
            self.btn_perf_run.setEnabled(True)
            self.btn_perf_cancel.setEnabled(False)
            self._show_perf(result)
        elif name == "tracking":
            self.btn_track_run.setEnabled(True)
            self._show_tracking(result)
        elif name == "sweep":
            self.btn_sweep_run.setEnabled(True)
            self._show_sweep(result)
        elif name == "weld":
            self.btn_weld_run.setEnabled(True)
            self._show_weld(result)

    def _on_job_failed(self, name: str, message: str) -> None:
        self.btn_cancel_job.setEnabled(False)
        self.btn_export_all.setEnabled(True)
        for btn in (self.btn_probe, self.btn_keyframes, self.btn_color_load,
                    self.btn_perf_run, self.btn_track_run, self.btn_sweep_run,
                    self.btn_weld_run):
            btn.setEnabled(True)
        self.btn_perf_cancel.setEnabled(False)
        self.status.setText(f"{name} 失败：{message.splitlines()[0]}")
        if self.events is not None:
            self.events.error(f"{name} 失败：{message}", source="JOB",
                              kind="job_failed")

    # ------------------------------------------------------------ 视频探测
    def _run_probe(self) -> None:
        if self.jobs.busy:
            return
        path = self.ed_probe_path.text().strip()
        if not self._require_video(path, "视频探测"):
            return
        self.btn_probe.setEnabled(False)
        self.btn_keyframes.setEnabled(False)
        self.jobs.start("probe", lambda _ctx: probe_video(path))

    def _run_keyframes(self) -> None:
        if self.jobs.busy:
            return
        path = self.ed_probe_path.text().strip()
        if not self._require_video(path, "关键帧"):
            return
        out = self.ed_probe_out.text().strip() or "frames/probe"
        count = int(self.sp_probe_count.value())
        self.btn_probe.setEnabled(False)
        self.btn_keyframes.setEnabled(False)
        self.jobs.start("keyframes", export_keyframes, path, out, count)

    def _show_probe(self, result) -> None:
        if not isinstance(result, dict) or not result.get("ok"):
            self.probe_info.setText(f"探测失败：{(result or {}).get('error', '')}")
            return
        self.probe_info.setText(
            f"{result.get('width')}×{result.get('height')} @ "
            f"{float(result.get('fps') or 0):.2f}fps · "
            f"{result.get('frames')} 帧 · {float(result.get('duration') or 0):.2f}s\n"
            f"{result.get('path')}")
        frame = grab_reference_frame(str(result.get("path")), 0.0)
        if frame is not None:
            self._frame = frame
            self._image = bgr_to_qimage(frame)
            self.probe_image.set_image(self._image)

    # ------------------------------------------------------------ 信号
    def _load_latest_record(self) -> None:
        rows = self.records.list_records(limit=1)
        if not rows:
            self.status.setText("还没有记录；先跑一轮检测")
            return
        rel = str(rows[0].get("signals_file") or "")
        if not rel:
            self.status.setText("最新记录没有信号文件")
            return
        self.ed_sig_path.setText(str(self.records.root / rel))
        self._load_signal_csv()

    def _load_signal_csv(self) -> None:
        path = self.ed_sig_path.text().strip()
        if not path or not Path(path).exists():
            self.sig_info.setText("CSV 不存在")
            return
        try:
            with open(path, encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh))
        except OSError as exc:
            self.sig_info.setText(f"读取失败：{exc}")
            return
        if not rows:
            self.sig_info.setText("CSV 为空")
            return
        self._rows = rows
        self._columns = list(rows[0].keys())
        numeric = []
        for key in self._columns:
            if key in ("t", "cycle_t"):
                continue
            try:
                float(rows[0].get(key, ""))
                numeric.append(key)
            except (TypeError, ValueError):
                continue
        self.sig_channels.blockSignals(True)
        self.sig_channels.clear()
        for i, key in enumerate(numeric):
            item = QListWidgetItem(key)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if i < 3 else Qt.Unchecked)
            self.sig_channels.addItem(item)
        self.sig_channels.blockSignals(False)
        self.sig_info.setText(f"{len(rows)} 行 · {len(numeric)} 个数值通道")
        self._draw_signal_csv()

    def _draw_signal_csv(self, *_args) -> None:
        if not self._rows:
            self.sig_chart.clear()
            return
        x_key = "cycle_t" if "cycle_t" in self._rows[0] else "t"
        colors = [theme.ACCENT, theme.DONE, theme.WARN, theme.PENDING,
                  "#B58CFF", "#4FD1C5", "#F6A6C1", "#8AB4F8"]
        series = []
        for i in range(self.sig_channels.count()):
            item = self.sig_channels.item(i)
            if item.checkState() != Qt.Checked:
                continue
            key = item.text()
            points = []
            step = max(1, len(self._rows) // 2500)
            for row in self._rows[::step]:
                try:
                    points.append((float(row.get(x_key, 0) or 0),
                                   float(row.get(key, 0) or 0)))
                except (TypeError, ValueError):
                    continue
            series.append({"name": key, "color": colors[i % len(colors)],
                           "points": points})
        self.sig_chart.set_series(series, [], "时间 (s)", "",
                                  bool(self.ck_normalize.isChecked()))

    # ------------------------------------------------------------ 取色
    def _run_color_frame(self) -> None:
        if self.jobs.busy:
            return
        path = self.ed_color_path.text().strip()
        if not self._require_video(path, "取色"):
            return
        t = float(self.sp_color_time.value())
        self.btn_color_load.setEnabled(False)
        self.jobs.start("color", lambda _ctx: grab_reference_frame(path, t))

    def _on_pick(self, x: int, y: int) -> None:
        if self._frame is None:
            return
        b, g, r = (int(v) for v in self._frame[y, x][:3])
        import cv2
        hsv = cv2.cvtColor(self._frame[y:y + 1, x:x + 1], cv2.COLOR_BGR2HSV)[0, 0]
        h, s, v = (int(a) for a in hsv)
        self.lb_bgr.setText(f"BGR  ({r:3d}, {g:3d}, {b:3d})")
        self.lb_hsv.setText(f"HSV  ({h:3d}, {s:3d}, {v:3d})")
        self.lb_xy.setText(f"坐标 ({x}, {y}) · 图像 {self._frame.shape[1]}×"
                           f"{self._frame.shape[0]}")

    def _copy_color(self) -> None:
        text = self.lb_hsv.text().replace("HSV  ", "").strip()
        if text:
            QApplication.clipboard().setText(text)
            self.status.setText(f"已复制 HSV {text}")

    # ------------------------------------------------------------ 性能体检
    def _run_perf(self) -> None:
        if self.jobs.busy:
            return
        station, recipe, calib = self.current_getter()
        if station is None or recipe is None or calib is None:
            QMessageBox.warning(self, "性能体检", "尚未加载工位/配方/标定。")
            return
        if self.engine_running() and station.camera.source in ("device", "rtsp"):
            QMessageBox.warning(self, "性能体检",
                                "实时相机正在检测，体检会抢设备；请先停止检测。")
            return
        # 体检使用当前工位源；如果页面里填了别的视频，复制一份工位配置替换源
        path = self.ed_perf_video.text().strip()
        if path and not self._require_video(path, "性能体检"):
            return
        if path and str(station.camera.source) == "file":
            from dataclasses import replace
            station = replace(station, camera=replace(station.camera,
                                                      fallback_file=path))
        self.btn_perf_run.setEnabled(False)
        self.btn_perf_cancel.setEnabled(True)
        self.perf_bar.setValue(0)
        self.perf_info.setText("运行中…")
        self.jobs.start("perf", pipeline_bench, station, recipe, calib,
                        float(self.sp_perf_start.value()),
                        float(self.sp_perf_duration.value()))

    def _show_perf(self, result) -> None:
        if not isinstance(result, dict) or not result.get("ok"):
            self.perf_info.setText(f"体检失败：{(result or {}).get('error', '')}")
            return
        steps = "\n".join(
            f"  {s.get('name')}: {s.get('status')} ({float(s.get('progress') or 0):.0%})"
            for s in result.get("steps") or [])
        self.perf_info.setText(
            f"{result.get('frames')} 帧 / {float(result.get('elapsed_s') or 0):.1f}s "
            f"→ {float(result.get('fps') or 0):.1f} FPS\n"
            f"跟踪 {float(result.get('track_ms') or 0):.1f}ms · "
            f"检测 {float(result.get('detect_ms') or 0):.1f}ms · "
            f"绘制 {float(result.get('render_ms') or 0):.1f}ms · "
            f"合计 {float(result.get('frame_ms') or 0):.1f}ms\n"
            f"失锁 {result.get('lost')} 帧 ({float(result.get('lost_rate') or 0) * 100:.2f}%) · "
            f"内点均值 {float(result.get('inliers_mean') or 0):.1f} / "
            f"最小 {result.get('inliers_min')}\n"
            f"工步末态：\n{steps}")
        if self.events is not None:
            self.events.info(
                f"性能体检完成：{result.get('frames')} 帧 / "
                f"{float(result.get('fps') or 0):.1f} FPS",
                source="JOB", kind="perf_done")

    # ------------------------------------------------------------ 跟踪精度
    def _run_tracking(self) -> None:
        if self.jobs.busy:
            return
        station, _recipe, _calib = self.current_getter()
        if station is None:
            QMessageBox.warning(self, "跟踪精度", "尚未加载工位配置。")
            return
        path = self.ed_track_path.text().strip()
        if not self._require_video(path, "跟踪精度"):
            return
        if self.engine_running() and station.camera.source in ("device", "rtsp"):
            QMessageBox.warning(self, "跟踪精度",
                                "实时相机正在检测；精度检查会抢设备，请先停止。")
            return
        self.btn_track_run.setEnabled(False)
        self.track_bar.setValue(0)
        self.track_info.setText("运行中…")
        self.jobs.start("tracking", tracking_check, path,
                        float(self.sp_track_start.value()),
                        float(self.sp_track_duration.value()),
                        {k: v for k, v in vars(station.tracking).items()})

    def _show_tracking(self, result) -> None:
        if not isinstance(result, dict) or not result.get("ok"):
            self.track_info.setText(f"检查失败：{(result or {}).get('error', '')}")
            return
        self.track_info.setText(
            f"{result.get('frames')} 帧 · 跟踪 {float(result.get('ms_mean') or 0):.2f}ms/帧 "
            f"(P95 {float(result.get('ms_p95') or 0):.2f}ms)\n"
            f"失锁 {result.get('lost')} 帧 ({float(result.get('lost_rate') or 0) * 100:.2f}%) · "
            f"内点均值 {float(result.get('inliers_mean') or 0):.1f} / "
            f"最小 {result.get('inliers_min')}\n"
            f"缩放范围 {result.get('scale_range')} · 旋转范围 "
            f"{[round(float(v), 3) for v in (result.get('angle_range') or [])]}")
        if self.events is not None:
            self.events.info(
                f"跟踪精度检查完成：{result.get('frames')} 帧，"
                f"失锁 {result.get('lost')} 帧", source="JOB", kind="tracking_done")

    # ------------------------------------------------------------ 单参数扫描
    def _refresh_sweep_steps(self) -> None:
        _station, recipe, _calib = self.current_getter()
        current = self.cb_sweep_step.currentData()
        self.cb_sweep_step.blockSignals(True)
        self.cb_sweep_step.clear()
        if recipe is not None:
            for i, step in enumerate(recipe.steps, start=1):
                self.cb_sweep_step.addItem(step.display_name(i), step.id)
        self.cb_sweep_step.blockSignals(False)
        idx = self.cb_sweep_step.findData(current)
        self.cb_sweep_step.setCurrentIndex(max(0, idx))
        self._sweep_step_changed()

    def _sweep_step_changed(self, *_args) -> None:
        _station, recipe, _calib = self.current_getter()
        self.cb_sweep_param.blockSignals(True)
        self.cb_sweep_param.clear()
        step_id = str(self.cb_sweep_step.currentData() or "")
        step = recipe.step_by_id(step_id) if recipe is not None else None
        if step is not None:
            for spec in param_specs(step.detector):
                if spec.get("kind") in ("int", "float"):
                    self.cb_sweep_param.addItem(
                        f"{spec.get('label', spec['key'])} ({spec['key']})",
                        spec["key"])
        self.cb_sweep_param.blockSignals(False)
        self._sweep_param_changed()

    def _sweep_param_changed(self, *_args) -> None:
        _station, recipe, _calib = self.current_getter()
        step_id = str(self.cb_sweep_step.currentData() or "")
        param = str(self.cb_sweep_param.currentData() or "")
        step = recipe.step_by_id(step_id) if recipe is not None else None
        spec = next((s for s in param_specs(step.detector)
                     if s.get("key") == param), None) if step else None
        if spec:
            default = float(spec.get("default") or 0.0)
            lo = float(spec.get("lo", default))
            hi = float(spec.get("hi", default))
            self.sp_sweep_min.setValue(lo)
            self.sp_sweep_max.setValue(hi)

    def _run_sweep(self) -> None:
        if self.jobs.busy:
            return
        station, recipe, calib = self.current_getter()
        if station is None or recipe is None or calib is None:
            QMessageBox.warning(self, "参数扫描", "尚未加载工位/配方/标定。")
            return
        step_id = str(self.cb_sweep_step.currentData() or "")
        param = str(self.cb_sweep_param.currentData() or "")
        if not step_id or not param:
            QMessageBox.warning(self, "参数扫描", "请先选择工步和数值参数。")
            return
        path = self.ed_sweep_path.text().strip()
        if path and not self._require_video(path, "参数扫描"):
            return
        if path and str(station.camera.source) == "file":
            from dataclasses import replace
            station = replace(station, camera=replace(station.camera,
                                                      fallback_file=path))
        self.btn_sweep_run.setEnabled(False)
        self.sweep_bar.setValue(0)
        self.sweep_info.setText("扫描中…")
        self.jobs.start("sweep", sweep_param, station, recipe, calib,
                        step_id, param,
                        float(self.sp_sweep_min.value()),
                        float(self.sp_sweep_max.value()),
                        int(self.sp_sweep_steps.value()),
                        float(self.sp_sweep_start.value()),
                        float(self.sp_sweep_duration.value()))

    def _show_sweep(self, result) -> None:
        if not isinstance(result, dict) or not result.get("ok"):
            self.sweep_info.setText(f"扫描失败：{(result or {}).get('error', '')}")
            return
        rows = result.get("results") or []
        best = result.get("best") or {}
        items = []
        for row in rows:
            label = f"{float(row.get('value') or 0):g}"
            if best and abs(float(row.get("value") or 0)
                            - float(best.get("value") or 0)) < 1e-9:
                items.append((label, float(row.get("progress") or 0), theme.DONE))
            else:
                items.append((label, float(row.get("progress") or 0), theme.ACCENT))
        self.sweep_chart.set_data(items, suffix="", max_value=1.0)
        self.sweep_info.setText(
            f"{result.get('step_id')} · {result.get('param')} · "
            f"{len(rows)} 个取值\n"
            f"最佳 {float(best.get('value') or 0):g} → 进度 "
            f"{float(best.get('progress') or 0):.0%} "
            f"({best.get('status', '')})\n"
            + "\n".join(f"  {float(r.get('value') or 0):g}: "
                        f"{float(r.get('progress') or 0):.0%} "
                        f"{r.get('status', '')}"
                        + (f" ({r.get('error')})" if r.get("error") else "")
                        for r in rows))
        if self.events is not None:
            self.events.info(
                f"参数扫描完成：{result.get('step_id')} / {result.get('param')}",
                source="JOB", kind="sweep_done")

    def _export_all(self) -> None:
        if self.jobs.busy:
            QMessageBox.information(self, "导出诊断", "已有诊断任务在运行，请稍候。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出全部诊断结果",
            f"diagnostics_{datetime.now():%Y%m%d_%H%M}.zip", "ZIP (*.zip)")
        if not path:
            return
        station, recipe, calib = self.current_getter()
        headers = [
            self.weld_table.horizontalHeaderItem(c).text()
            if self.weld_table.horizontalHeaderItem(c) else ""
            for c in range(self.weld_table.columnCount())]
        weld_rows = [
            [self.weld_table.item(r, c).text()
             if self.weld_table.item(r, c) else ""
             for c in range(self.weld_table.columnCount())]
            for r in range(self.weld_table.rowCount())]
        try:
            from scope.version import __version__
        except Exception:
            __version__ = ""
        payload = {
            "texts": {
                "probe": self.probe_info.text(),
                "color": "\n".join(
                    [self.lb_bgr.text(), self.lb_hsv.text(), self.lb_xy.text()]),
                "perf": self.perf_info.text(),
                "tracking": self.track_info.text(),
                "sweep": self.sweep_info.text(),
                "weld": self.weld_info.text(),
                "recording": self.rec_info.toPlainText(),
            },
            "signals": {"columns": list(self._columns), "rows": list(self._rows)},
            "weld": {"headers": headers, "rows": weld_rows},
            "frame": self._frame,
            "meta": {
                "exported_at": datetime.now().astimezone().isoformat(
                    timespec="seconds"),
                "app_version": __version__,
                "station": getattr(station, "id", ""),
                "recipe": getattr(recipe, "id", ""),
                "calibration": getattr(calib, "id", ""),
                "probe_video": self.ed_probe_path.text().strip(),
                "signal_csv": self.ed_sig_path.text().strip(),
                "keyframe_dir": self.ed_probe_out.text().strip(),
            },
        }
        self.btn_export_all.setEnabled(False)
        if not self.jobs.start("export_all", export_diagnostics_zip, payload,
                               self.ed_probe_out.text().strip(), path):
            self.btn_export_all.setEnabled(True)
            QMessageBox.information(self, "导出诊断", "已有任务在运行，请稍候。")

    def _export_weld_csv(self) -> None:
        if self.weld_table.rowCount() == 0:
            QMessageBox.information(self, "导出逐环", "还没有焊环检查结果。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出逐环结果", "weld_rings.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow([
                    self.weld_table.horizontalHeaderItem(c).text()
                    if self.weld_table.horizontalHeaderItem(c) else ""
                    for c in range(self.weld_table.columnCount())])
                for r in range(self.weld_table.rowCount()):
                    writer.writerow([
                        self.weld_table.item(r, c).text()
                        if self.weld_table.item(r, c) else ""
                        for c in range(self.weld_table.columnCount())])
        except OSError as exc:
            QMessageBox.critical(self, "导出逐环", f"写入失败：{exc}")
            return
        self.status.setText(f"逐环结果已导出：{path}")

    def _run_weld(self) -> None:
        if self.jobs.busy:
            return
        station, recipe, calib = self.current_getter()
        if station is None or recipe is None or calib is None:
            QMessageBox.warning(self, "焊环检查", "尚未加载工位/配方/标定。")
            return
        path = self.ed_weld_path.text().strip()
        if path and not self._require_video(path, "焊环检查"):
            return
        if path and str(station.camera.source) == "file":
            from dataclasses import replace
            station = replace(station, camera=replace(station.camera,
                                                      fallback_file=path))
        if self.engine_running() and station.camera.source in ("device", "rtsp"):
            QMessageBox.warning(self, "焊环检查",
                                "实时相机正在检测；检查会抢设备，请先停止。")
            return
        start = float(self.sp_weld_start.value())
        end = max(start + 1.0, float(self.sp_weld_end.value()))
        self.btn_weld_run.setEnabled(False)
        self.weld_bar.setValue(0)
        self.weld_info.setText("分析中…")
        self.jobs.start("weld", weld_probe, station, recipe, calib, end, start)

    def _show_weld(self, result) -> None:
        if not isinstance(result, dict) or not result.get("ok"):
            self.weld_info.setText(f"检查失败：{(result or {}).get('error', '')}")
            return
        rings = result.get("rings") or []
        self.weld_table.setRowCount(0)
        for ring in rings:
            row = self.weld_table.rowCount()
            self.weld_table.insertRow(row)
            values = (
                ring.get("name", ""), ring.get("state", ""),
                "是" if ring.get("marked") else "否",
                f"{float(ring.get('marked_at') or 0):.3f}s",
                f"{float(ring.get('line_ratio') or 0):.4f}",
                f"{float(ring.get('dark_ratio') or 0):.4f}",
                f"{'OK ' if ring.get('baseline_ok') else '弱 '}"
                f"{ring.get('base_frames', 0)}帧/"
                f"{float(ring.get('pad_ratio') or 0):.2f}",
                f"{'接触' if ring.get('contact') else '—'} / "
                f"{float(ring.get('glare') or 0):.2f}",
            )
            for col, text in enumerate(values):
                item = QTableWidgetItem(str(text))
                if col == 2:
                    item.setForeground(QColor(theme.DONE if ring.get("marked")
                                              else theme.DIM))
                self.weld_table.setItem(row, col, item)
        self.weld_info.setText(
            f"{result.get('marked')}/{result.get('total')} 已标记 · "
            f"contact中确认 {result.get('premature_contact', 0)} · "
            f"等待环 {result.get('waiting_ring') or '—'} · "
            f"待补做 {', '.join(result.get('backfill') or []) or '—'}\n"
            f"分析 {result.get('frames')} 帧，到 {result.get('end_s')}s")
        if self.events is not None:
            self.events.info(
                f"焊环检查完成：{result.get('marked')}/{result.get('total')}",
                source="JOB", kind="weld_probe")

    # ------------------------------------------------------------ 生命周期
    def on_show(self) -> None:
        if not self.ed_probe_path.text().strip():
            self.ed_probe_path.setText(self._default_video())
        if not self.ed_color_path.text().strip():
            self.ed_color_path.setText(self._default_video())
        if not self.ed_perf_video.text().strip():
            self.ed_perf_video.setText(self._default_video())
        if not self.ed_track_path.text().strip():
            self.ed_track_path.setText(self._default_video())
        if not self.ed_sweep_path.text().strip():
            self.ed_sweep_path.setText(self._default_video())
        if not self.ed_weld_path.text().strip():
            self.ed_weld_path.setText(self._default_video())
        self._refresh_sweep_steps()
        if not self._rec_check_done:
            self._rec_check_done = True
            self._run_recording_check()

    def shutdown(self) -> None:
        self.jobs.shutdown()

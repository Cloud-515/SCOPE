"""选择视频源对话框：导入视频文件 / 使用摄像头 / 接 RTSP 流。

选源与开始识别是两件事：这里只负责确定"看哪一路画面"，是否开始识别
仍由主界面的「开始检测」按钮决定。选定后可以顺手存成该工位的默认视频源，
下次打开就带出来。
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, QRadioButton,
                               QSpinBox, QVBoxLayout, QWidget)

from .. import theme
from ..services.jobs import JobRunner
from ..widgets.video_view import VideoView


def _probe_quietly(fn, *args):
    """探测设备/流时压掉 OpenCV 打到控制台的断言与警告。

    探测不存在的摄像头序号时 OpenCV 会直接往 stderr 打 "Camera index out of
    range" 之类的信息，属于正常探测行为，不该吓到使用者。
    （注意：日志级别在 cv2.utils.logging 下，不是 cv2.getLogLevel。）
    """
    logging = getattr(getattr(cv2, "utils", None), "logging", None)
    restore = None
    if logging is not None:
        try:
            restore = logging.getLogLevel()
            logging.setLogLevel(logging.LOG_LEVEL_SILENT)
        except Exception:
            restore = None
    try:
        return fn(*args)
    finally:
        if restore is not None:
            try:
                logging.setLogLevel(restore)
            except Exception:
                pass


def probe_file(path: str) -> dict:
    """读取视频文件的基本信息。"""
    if not path or not Path(path).exists():
        return {"ok": False, "error": "文件不存在"}
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"ok": False, "error": "无法打开（编码不受支持？）"}
    info = {"ok": True, "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    info["duration"] = info["frames"] / info["fps"] if info["fps"] > 0 else 0.0
    return info


def probe_camera(index: int, settings: dict | None = None) -> dict:
    """探测某个摄像头序号是否可用；可同时下发工位里的分辨率/曝光参数。"""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return {"ok": False, "error": f"设备 {index} 打不开"}
    status = {}
    if settings:
        try:
            from scope.pipeline import _apply_capture_settings
            status = _apply_capture_settings(cap, settings)
        except Exception as exc:
            status = {"notes": [f"参数下发失败：{exc}"]}
    info = {"ok": True, "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            "camera": status}
    cap.release()
    return info


def probe_stream(url: str, timeout_ms: int = 5000) -> dict:
    """探测 RTSP / 网络流（打开超时用 OpenCV 参数尽力限制）。"""
    if not url:
        return {"ok": False, "error": "地址为空"}
    cap = _open_capture(url, is_camera=True, timeout_ms=timeout_ms)
    if not cap.isOpened():
        return {"ok": False, "error": "连接失败"}
    ok, frame = cap.read()
    info = {"ok": bool(ok),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            "error": "" if ok else "连上了但读不到画面"}
    cap.release()
    return info


def _open_capture(source, is_camera: bool, timeout_ms: int = 5000):
    """打开视频源；网络流带 open/read 超时，避免地址不通时无限等待。"""
    if isinstance(source, str) and "://" in source:
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms]
        read_timeout = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
        if read_timeout is not None:
            params += [read_timeout, timeout_ms]
        try:
            return cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
        except Exception:                          # 老版本没有该重载
            return cv2.VideoCapture(source)
    return cv2.VideoCapture(source)


def grab_frame(source, is_camera: bool = True, timeout_ms: int = 5000):
    """抓一帧用于预览；读不到返回 None。RTSP 用超时，避免卡住调用线程。"""
    cap = _open_capture(source, is_camera=is_camera, timeout_ms=timeout_ms)
    if not cap.isOpened():
        return None
    for _ in range(3 if is_camera else 1):         # 摄像头前几帧常常还没曝光好
        ok, frame = cap.read()
        if not ok:
            frame = None
    cap.release()
    return frame


# ---------------------------------------------------------------- 后台探测
# 探测/抓帧全部放后台线程：坏 RTSP 地址、被占用的摄像头都不该冻住对话框。
# 这些函数只碰 OpenCV，不碰 Qt 控件。

def _job_file(ctx, path: str, preview: bool) -> dict:
    info = probe_file(path)
    frame = grab_frame(path, is_camera=False) if preview and info.get("ok") else None
    return {"kind": "file", "info": info, "frame": frame}


def _job_camera(ctx, index: int, settings: dict | None, preview: bool) -> dict:
    info = _probe_quietly(probe_camera, index, settings)
    frame = _probe_quietly(grab_frame, index, True) \
        if preview and info.get("ok") else None
    return {"kind": "camera", "index": int(index), "info": info, "frame": frame}


def _job_rtsp(ctx, url: str, preview: bool) -> dict:
    info = _probe_quietly(probe_stream, url)
    frame = _probe_quietly(grab_frame, url, True) \
        if preview and info.get("ok") else None
    return {"kind": "rtsp", "info": info, "frame": frame}


def _job_scan_cameras(ctx) -> list:
    found = []
    for idx in range(4):
        if ctx.cancelled():
            break
        ctx.progress(idx * 25, f"探测设备 #{idx}")
        info = _probe_quietly(probe_camera, idx)
        if info.get("ok") and info.get("width"):
            found.append(f"#{idx} {info['width']}×{info['height']}"
                         f"@{info['fps']:.0f}")
    return found


def _job_hik_scan(ctx) -> list:
    from scope.hik_capture import scan_hik_devices
    return scan_hik_devices()


def _job_hik(ctx, settings: dict, preview: bool) -> dict:
    from scope.hik_capture import probe_hik_capture
    res = probe_hik_capture(settings, preview=bool(preview), timeout_s=2.0)
    return {"kind": "hik", "info": res.get("info") or {},
            "frame": res.get("frame")}


class SourceDialog(QDialog):
    """视频源选择。``current`` 为工位里现有的相机配置（dict）。"""

    def __init__(self, current: dict | None = None, calib=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("选择视频源")
        self.setMinimumWidth(620)
        self.calib = calib
        self._cur = dict(current or {})
        self._frame = None
        self._job_meta: tuple[str, bool] = ("", False)
        self.jobs = JobRunner(self)
        self.jobs.busyChanged.connect(self._on_busy_changed)
        self.jobs.finished.connect(self._on_job_finished)
        self.jobs.failed.connect(self._on_job_failed)
        cur = current or {}

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(10)

        hint = QLabel("选好视频源后回到主界面点「开始检测」才会开始识别。")
        hint.setProperty("role", "dim")
        root.addWidget(hint)

        # ---------------- 源类型
        kind_row = QHBoxLayout()
        self.rb_file = QRadioButton("导入视频文件")
        self.rb_cam = QRadioButton("使用摄像头")
        self.rb_rtsp = QRadioButton("RTSP / 网络流")
        self.rb_hik = QRadioButton("海康工业相机")
        for rb in (self.rb_file, self.rb_cam, self.rb_rtsp, self.rb_hik):
            rb.toggled.connect(self._sync_pages)
            kind_row.addWidget(rb)
        kind_row.addStretch(1)
        root.addLayout(kind_row)

        # ---------------- 视频文件页
        self.page_file = QWidget()
        f = QFormLayout(self.page_file)
        f.setContentsMargins(0, 0, 0, 0)
        path_row = QHBoxLayout()
        self.ed_file = QLineEdit(str(cur.get("fallback_file", "")))
        self.ed_file.setPlaceholderText("选择一段工件视频，例如 参考视频.mp4")
        self.btn_browse = QPushButton("浏览…")
        self.btn_browse.clicked.connect(self._browse)
        path_row.addWidget(self.ed_file, 1)
        path_row.addWidget(self.btn_browse)
        f.addRow("文件", self._wrap(path_row))
        self.lb_file_info = QLabel("—")
        self.lb_file_info.setProperty("role", "dim")
        self.lb_file_info.setWordWrap(True)
        f.addRow("信息", self.lb_file_info)

        # ---------------- 摄像头页
        self.page_cam = QWidget()
        c = QFormLayout(self.page_cam)
        c.setContentsMargins(0, 0, 0, 0)
        idx_row = QHBoxLayout()
        self.sp_index = QSpinBox()
        self.sp_index.setRange(0, 15)
        self.sp_index.setValue(int(cur.get("device_index", 0) or 0))
        self.btn_scan = QPushButton("扫描可用摄像头")
        self.btn_scan.clicked.connect(self._scan_cameras)
        idx_row.addWidget(self.sp_index)
        idx_row.addWidget(self.btn_scan)
        idx_row.addStretch(1)
        c.addRow("设备序号", self._wrap(idx_row))
        self.cb_res = QComboBox()
        for label in ("用相机默认", "1920×1080", "1280×720", "640×480"):
            self.cb_res.addItem(label)
        c.addRow("分辨率", self.cb_res)
        self.lb_cam_info = QLabel("—")
        self.lb_cam_info.setProperty("role", "dim")
        self.lb_cam_info.setWordWrap(True)
        c.addRow("信息", self.lb_cam_info)

        # ---------------- RTSP 页
        self.page_rtsp = QWidget()
        r = QFormLayout(self.page_rtsp)
        r.setContentsMargins(0, 0, 0, 0)
        rtsp_row = QHBoxLayout()
        self.ed_rtsp = QLineEdit(str(cur.get("rtsp", "")))
        self.ed_rtsp.setPlaceholderText("rtsp://用户:密码@192.168.1.64:554/Streaming/Channels/101")
        self.btn_test = QPushButton("测试连接")
        self.btn_test.clicked.connect(self._test_rtsp)
        rtsp_row.addWidget(self.ed_rtsp, 1)
        rtsp_row.addWidget(self.btn_test)
        r.addRow("地址", self._wrap(rtsp_row))
        self.lb_rtsp_info = QLabel("—")
        self.lb_rtsp_info.setProperty("role", "dim")
        self.lb_rtsp_info.setWordWrap(True)
        r.addRow("信息", self.lb_rtsp_info)

        # ---------------- 海康 USB3 工业相机页（MVS SDK）
        self.page_hik = QWidget()
        hk = QFormLayout(self.page_hik)
        hk.setContentsMargins(0, 0, 0, 0)
        hik_row = QHBoxLayout()
        self.cb_hik = QComboBox()
        self.cb_hik.setMinimumContentsLength(30)
        cur_serial = str(cur.get("hik_serial", "") or "")
        if cur_serial:
            self.cb_hik.addItem(f"{cur_serial}", cur_serial)
        self.btn_hik_scan = QPushButton("扫描海康相机")
        self.btn_hik_scan.clicked.connect(self._scan_hik)
        hik_row.addWidget(self.cb_hik, 1)
        hik_row.addWidget(self.btn_hik_scan)
        hk.addRow("相机", self._wrap(hik_row))
        self.lb_hik_info = QLabel("—")
        self.lb_hik_info.setProperty("role", "dim")
        self.lb_hik_info.setWordWrap(True)
        hk.addRow("信息", self.lb_hik_info)

        for page in (self.page_file, self.page_cam, self.page_rtsp, self.page_hik):
            root.addWidget(page)

        # ---------------- 预览
        self.preview_note = QLabel("预览：")
        self.preview_note.setProperty("role", "dim")
        root.addWidget(self.preview_note)
        self.preview = VideoView("选择后点「抓取预览」")
        self.preview.setMinimumHeight(190)
        root.addWidget(self.preview)

        # ---------------- 底部
        self.lb_warn = QLabel("")
        self.lb_warn.setWordWrap(True)
        self.lb_warn.setProperty("role", "caption")
        self.lb_warn.setStyleSheet(f"color:{theme.WARN};")
        root.addWidget(self.lb_warn)

        self.ck_save = QCheckBox("存为该工位的默认视频源")
        self.ck_save.setChecked(True)
        root.addWidget(self.ck_save)

        btn_row = QHBoxLayout()
        self.btn_preview = QPushButton("抓取预览")
        self.btn_preview.clicked.connect(self._grab_preview)
        self.btn_ok = QPushButton("确定")
        self.btn_ok.setProperty("role", "primary")
        self.btn_ok.clicked.connect(self.accept)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_preview)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_ok)
        root.addLayout(btn_row)

        # 初始选中
        src = str(cur.get("source", "file"))
        self.rb_cam.setChecked(src == "device")
        self.rb_rtsp.setChecked(src == "rtsp")
        self.rb_hik.setChecked(src == "hik")
        self.rb_file.setChecked(src not in ("device", "rtsp", "hik"))
        self._sync_pages()
        if self.rb_file.isChecked() and self.ed_file.text():
            self._probe_current_file()

    # ------------------------------------------------------------ 工具
    @staticmethod
    def _wrap(layout) -> QWidget:
        w = QWidget()
        w.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        return w

    def _sync_pages(self) -> None:
        self.page_file.setVisible(self.rb_file.isChecked())
        self.page_cam.setVisible(self.rb_cam.isChecked())
        self.page_rtsp.setVisible(self.rb_rtsp.isChecked())
        self.page_hik.setVisible(self.rb_hik.isChecked())
        if hasattr(self, "preview") and not self.jobs.busy:
            # 切换源类型后旧预览会让人误以为新源已验证
            self.preview.clear("选择后点「抓取预览」")
            self.preview_note.setText("预览：")
        self.adjustSize()

    def _warn(self, text: str) -> None:
        self.lb_warn.setText(text)

    # ------------------------------------------------------------ 后台探测
    def _start_job(self, kind: str, fn, *args, preview: bool = False) -> None:
        if self.jobs.busy:
            self.lb_warn.setText("正在探测，请等当前探测结束…")
            return
        self._job_meta = (kind, bool(preview))
        self.lb_warn.setText("正在探测视频源…")
        if not self.jobs.start(kind, fn, *args):
            self.lb_warn.setText("上一个探测任务还没结束，请稍候…")

    def _on_busy_changed(self, busy: bool) -> None:
        for widget in (self.rb_file, self.rb_cam, self.rb_rtsp, self.rb_hik,
                       self.btn_browse, self.btn_scan, self.btn_test,
                       self.btn_hik_scan, self.cb_hik,
                       self.btn_preview, self.ed_file, self.ed_rtsp,
                       self.sp_index, self.btn_ok):
            widget.setEnabled(not busy)
        self.btn_preview.setText("探测中…" if busy else "抓取预览")
        self.setCursor(Qt.WaitCursor if busy else Qt.ArrowCursor)

    def _on_job_finished(self, name: str, result) -> None:
        kind, preview = self._job_meta
        self._job_meta = ("", False)
        self.lb_warn.setText("")
        if kind == "scan" or name == "scan":
            found = result or []
            self.lb_cam_info.setText(
                "可用设备：" + ("、".join(found) if found
                                else "未发现（检查是否被其他程序占用）"))
            return
        if kind == "hikscan" or name == "hikscan":
            devices = result or []
            self.cb_hik.blockSignals(True)
            keep = self._hik_serial()
            self.cb_hik.clear()
            for dev in devices:
                serial = str(dev.get("serial", "") or "")
                model = str(dev.get("model", "") or "")
                label = f"{serial} · {model}" if serial else f"(无序列号) · {model}"
                self.cb_hik.addItem(label, serial)
            if keep:
                idx = self.cb_hik.findData(keep)
                if idx < 0:
                    self.cb_hik.addItem(keep, keep)
                    idx = self.cb_hik.count() - 1
                self.cb_hik.setCurrentIndex(idx)
            self.cb_hik.blockSignals(False)
            if devices:
                self.lb_hik_info.setText(
                    f"发现 {len(devices)} 台海康相机，请选择序列号后点「抓取预览」")
            else:
                self.lb_hik_info.setText(
                    "未发现海康 USB3 相机（检查电源、USB3 线和 MVS 驱动）")
            return
        data = result or {}
        info = data.get("info") or {}
        frame = data.get("frame") if preview else None
        if kind == "file":
            if not self._apply_file_info(info):
                return
        elif kind == "camera":
            if not self._apply_camera_info(info, int(data.get("index", 0))):
                return
        elif kind == "rtsp":
            if not self._apply_rtsp_info(info):
                return
        elif kind == "hik":
            if not self._apply_hik_info(info):
                return
        if preview:
            self._apply_preview(frame)

    def _on_job_failed(self, name: str, message: str) -> None:
        kind, _preview = self._job_meta
        self._job_meta = ("", False)
        text = str(message).splitlines()[0][:300] if message else "未知错误"
        if kind == "scan" or name == "scan":
            self.lb_cam_info.setText(f"扫描失败：{text}")
        elif kind == "hikscan" or name == "hikscan":
            self.lb_hik_info.setText(f"扫描失败：{text}")
        elif kind == "file":
            self.lb_file_info.setText(f"读取失败：{text}")
        elif kind == "camera":
            self.lb_cam_info.setText(f"探测失败：{text}")
        elif kind == "hik":
            self.lb_hik_info.setText(f"探测失败：{text}")
        else:
            self.lb_rtsp_info.setText(f"连接失败：{text}")
        self.preview.clear("读不到画面")
        self.lb_warn.setText(f"探测失败：{text}")

    def _apply_file_info(self, info: dict) -> bool:
        if not info.get("ok"):
            self.lb_file_info.setText(info.get("error") or "文件读取失败")
            return False
        self.lb_file_info.setText(
            f"{info['width']}×{info['height']} @ {info['fps']:.1f}fps · "
            f"{info['frames']} 帧 · 约 {info['duration']:.1f}s")
        self._check_calib(info["width"], info["height"])
        return True

    def _apply_camera_info(self, info: dict, index: int) -> bool:
        if not info.get("ok"):
            self.lb_cam_info.setText(info.get("error") or "摄像头打不开")
            return False
        self.lb_cam_info.setText(f"设备 #{index} {info['width']}×{info['height']}")
        self._check_calib(info["width"], info["height"])
        return True

    def _apply_rtsp_info(self, info: dict) -> bool:
        if not info.get("ok"):
            self.lb_rtsp_info.setText(info.get("error") or "连接失败")
            return False
        self.lb_rtsp_info.setText(f"连接成功 {info['width']}×{info['height']} "
                                  f"@{info['fps']:.1f}fps")
        self._check_calib(info["width"], info["height"])
        return True

    def _apply_hik_info(self, info: dict) -> bool:
        if not info.get("ok"):
            self.lb_hik_info.setText(info.get("error") or "海康相机打不开")
            return False
        notes = (info.get("camera") or {}).get("notes") or []
        serial = str(info.get("serial") or "")
        model = str(info.get("model") or "")
        self.lb_hik_info.setText(
            f"{serial} · {model} · {int(info['width'])}×{int(info['height'])} "
            f"@{float(info['fps'] or 0):.1f}fps"
            + ("；" + "；".join(notes) if notes else ""))
        self._check_calib(info["width"], info["height"])
        return True

    def _apply_preview(self, frame) -> None:
        if frame is None:
            self.preview.clear("读不到画面")
            self.preview_note.setText("预览：")
            return
        self._frame = frame
        self.preview.clear("")
        self.preview.set_frame(frame)
        self.preview_note.setText("预览（该帧仅用于确认画面，不参与识别）：")

    def _check_calib(self, width: int, height: int) -> None:
        """视频源与标定参考帧尺寸不一致时提醒（ROI 很可能对不上）。"""
        if self.calib is None or not width or not height:
            return
        cw, ch = self.calib.frame_size
        if (int(cw), int(ch)) != (int(width), int(height)):
            self._warn(f"注意：该视频源是 {width}×{height}，而标定 "
                       f"{self.calib.id} 的参考帧是 {cw}×{ch}，"
                       f"ROI 定义在参考帧坐标系里，尺寸不同会导致 ROI 对不上，"
                       f"需要重新标定。")
        elif (self.calib.source_video and self.rb_file.isChecked()
              and os.path.basename(self.ed_file.text().strip())
              != os.path.basename(self.calib.source_video)):
            self._warn(f"提示：标定 {self.calib.id} 是在"
                       f"「{self.calib.source_video}」上做的，换了视频建议重新标定。")
        else:
            self._warn("")

    # ------------------------------------------------------------ 文件
    def _browse(self) -> None:
        start = Path(self.ed_file.text()).parent if self.ed_file.text() else Path.cwd()
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", str(start),
            "视频文件 (*.mp4 *.avi *.mkv *.mov *.flv *.wmv *.m4v);;所有文件 (*)")
        if path:
            self.ed_file.setText(path)
            self._probe_current_file()

    def _probe_current_file(self) -> None:
        path = self.ed_file.text().strip()
        if not path:
            return
        self._start_job("file", _job_file, path, False)

    # ------------------------------------------------------------ 摄像头
    def _scan_cameras(self) -> None:
        self._start_job("scan", _job_scan_cameras)

    def _scan_hik(self) -> None:
        self._start_job("hikscan", _job_hik_scan)

    def _test_rtsp(self) -> None:
        self._start_job("rtsp", _job_rtsp, self.ed_rtsp.text().strip(), False)

    def _hik_serial(self) -> str:
        idx = self.cb_hik.currentIndex()
        data = self.cb_hik.currentData()
        if data:
            return str(data).strip()
        text = self.cb_hik.currentText().strip()
        return text.split(" · ", 1)[0].strip() if " · " in text else text

    def _hik_settings(self) -> dict:
        settings = dict(self._cur)
        settings["source"] = "hik"
        settings["hik_serial"] = self._hik_serial()
        return settings

    # ------------------------------------------------------------ 预览
    def _grab_preview(self) -> None:
        if self.rb_file.isChecked():
            self._start_job("file", _job_file,
                            self.ed_file.text().strip(), True, preview=True)
        elif self.rb_cam.isChecked():
            self._start_job("camera", _job_camera, self.sp_index.value(),
                            None, True, preview=True)
        elif self.rb_hik.isChecked():
            self._start_job("hik", _job_hik, self._hik_settings(),
                            True, preview=True)
        else:
            self._start_job("rtsp", _job_rtsp,
                            self.ed_rtsp.text().strip(), True, preview=True)

    # ------------------------------------------------------------ 结果
    def selected(self) -> dict:
        """返回选中配置（含是否保存到工位）。"""
        if self.rb_cam.isChecked():
            res = self.cb_res.currentText()
            width, height = 0, 0
            if "×" in res:
                width, height = (int(v) for v in res.replace(" ", "").split("×"))
            return {"source": "device", "device_index": self.sp_index.value(),
                    "rtsp": "", "fallback_file": self.ed_file.text().strip(),
                    "width": width, "height": height, "save": self.ck_save.isChecked()}
        if self.rb_rtsp.isChecked():
            return {"source": "rtsp", "device_index": 0,
                    "rtsp": self.ed_rtsp.text().strip(),
                    "fallback_file": self.ed_file.text().strip(),
                    "width": 0, "height": 0, "save": self.ck_save.isChecked()}
        if self.rb_hik.isChecked():
            return {"source": "hik", "device_index": 0, "rtsp": "",
                    "hik_serial": self._hik_serial(),
                    "fallback_file": self.ed_file.text().strip(),
                    "width": 0, "height": 0, "save": self.ck_save.isChecked()}
        path = self.ed_file.text().strip()
        return {"source": "file", "device_index": 0, "rtsp": "",
                "fallback_file": path, "width": 0, "height": 0,
                "save": self.ck_save.isChecked()}

    def accept(self) -> None:                      # noqa: D102
        if self.jobs.busy:
            self.lb_warn.setText("正在探测视频源，请等探测结束再确定。")
            return
        sel = self.selected()
        if sel["source"] == "file" and not sel["fallback_file"]:
            self.lb_file_info.setText("请先选择一个视频文件")
            return
        if sel["source"] == "file" and not Path(sel["fallback_file"]).exists():
            self.lb_file_info.setText("文件不存在，请重新选择")
            return
        if sel["source"] == "rtsp" and not sel["rtsp"]:
            self.lb_rtsp_info.setText("请填写 RTSP 地址")
            return
        if sel["source"] == "hik" and not sel.get("hik_serial"):
            self.lb_hik_info.setText("请先点「扫描海康相机」并选择一台相机")
            return
        super().accept()

    def done(self, result: int) -> None:             # noqa: D102
        # 关闭对话框时后台探测可能还在 cv2 里阻塞；先中断并等待，避免
        # QThread 在运行中被析构导致 Qt abort。正常探测完成时这里是空操作。
        try:
            self.jobs.shutdown(2000)
        except Exception:
            pass
        super().done(result)

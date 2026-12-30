"""海康相机实时预览与曝光/增益调节对话框。

预览使用连续采集且不锁帧率：长曝光时由相机自动降低帧率。每次调参暂停
取流→下发参数→恢复取流（MVS 在持续取流时连续改参数会报 USB 写错误并
停流）。点「应用回工位配置」才把当前手动值写回工位表单。
"""
from __future__ import annotations

import math
import threading
import time

import cv2
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (QDialog, QDoubleSpinBox, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QSlider, QVBoxLayout)

from .. import theme
from ..widgets.video_view import VideoView

SLIDER_STEPS = 1000


def _slider_to_value(pos: int, lo: float, hi: float, log_scale: bool) -> float:
    if hi <= lo:
        return float(lo)
    frac = max(0, min(SLIDER_STEPS, int(pos))) / float(SLIDER_STEPS)
    if log_scale and lo > 0:
        return float(lo * (hi / lo) ** frac)
    return float(lo + (hi - lo) * frac)


def _value_to_slider(value: float, lo: float, hi: float, log_scale: bool) -> int:
    if hi <= lo:
        return 0
    v = max(float(lo), min(float(hi), float(value)))
    if log_scale and lo > 0:
        frac = math.log(v / lo) / math.log(hi / lo)
    else:
        frac = (v - lo) / (hi - lo)
    return int(round(max(0.0, min(1.0, frac)) * SLIDER_STEPS))


class _PreviewWorker(QThread):
    """后台线程：打开相机、限速 15fps 输出预览帧、处理参数调节。"""

    frameReady = Signal(object, float)
    opened = Signal(dict)
    paramsApplied = Signal(dict)
    failed = Signal(str)

    def __init__(self, settings: dict, parent=None) -> None:
        super().__init__(parent)
        self.settings = dict(settings)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._pending: dict | None = None
        try:
            self._exposure_s = max(
                0.0, float(self.settings.get("exposure_us", 0.0)) / 1e6)
        except (TypeError, ValueError):
            self._exposure_s = 0.0

    def stop(self) -> None:
        self._stop.set()

    def request_params(self, params: dict) -> None:
        with self._lock:
            pending = dict(self._pending or {})
            pending.update(params)
            self._pending = pending

    def run(self) -> None:                         # noqa: D102 - QThread
        cap = None
        try:
            from scope.hik_capture import HikCapture

            def reopen_capture():
                """USB 控制接口异常后释放旧句柄并重新打开相机。"""
                nonlocal cap
                old = cap
                cap = None
                if old is not None:
                    try:
                        old.release()
                    except Exception:              # noqa: BLE001
                        pass
                last_exc = None
                for _attempt in range(6):
                    if self._stop.is_set():
                        return None
                    time.sleep(0.4)
                    try:
                        return HikCapture(self.settings)
                    except Exception as exc:       # noqa: BLE001
                        last_exc = exc
                raise RuntimeError(f"重连相机失败：{last_exc}")

            cap = HikCapture(self.settings)
            info = {
                "width": int(cap.width),
                "height": int(cap.height),
                "fps": float(cap.fps),
                "serial": cap.serial,
                "model": cap.model,
                "camera": dict(cap.camera_status or {}),
            }
            ranges = cap.param_ranges()
            self.opened.emit({"info": info, "ranges": ranges})
            last_frame = 0.0
            last_ok = time.monotonic()
            restarts = 0
            while not self._stop.is_set():
                pending = None
                with self._lock:
                    if self._pending is not None:
                        pending = self._pending
                        self._pending = None
                if pending is not None:
                    if "exposure_us" in pending:
                        self.settings["exposure_us"] = pending["exposure_us"]
                    if "gain_db" in pending:
                        self.settings["gain_db"] = pending["gain_db"]
                    if "fps" in pending:
                        self.settings["fps"] = float(pending["fps"])
                    color_req = {}
                    for key in ("color_r_gain", "color_g_gain", "color_b_gain"):
                        if key in pending:
                            color_req[key] = pending[key]
                            self.settings[key] = pending.pop(key)
                    if color_req:
                        try:
                            gains = cap._color_gains
                            got = cap.set_color_gains(
                                color_req.get("color_r_gain", gains[0]),
                                color_req.get("color_g_gain", gains[1]),
                                color_req.get("color_b_gain", gains[2]))
                            self.paramsApplied.emit(
                                {"ok": True, "color_gains": list(got),
                                 "notes": []})
                        except Exception as exc:       # noqa: BLE001
                            self.paramsApplied.emit(
                                {"ok": False, "notes": [str(exc)]})
                    if pending:
                        res = {"ok": False, "notes": []}
                        try:
                            res = cap.apply_live_params(**pending)
                            if res.get("exposure_us") is not None:
                                self._exposure_s = max(
                                    0.0, float(res["exposure_us"]) / 1e6)
                                self.settings["exposure_us"] = float(
                                    res["exposure_us"])
                            if res.get("gain_db") is not None:
                                self.settings["gain_db"] = float(res["gain_db"])
                        except Exception as exc:       # noqa: BLE001
                            res = {"ok": False, "notes": [str(exc)]}
                        if not res.get("ok"):
                            # 写参数遇到 USB 错误后旧句柄通常不可再恢复，
                            # 直接重开相机（按最新保存的参数恢复）。
                            try:
                                cap = reopen_capture()
                                if cap is None:
                                    break
                                self.paramsApplied.emit(
                                    {"ok": True, "notes": [
                                        "相机通信异常，已自动重连"]})
                                last_ok = time.monotonic()
                                restarts = 0
                            except Exception as exc:   # noqa: BLE001
                                self.paramsApplied.emit(
                                    {"ok": False, "notes": [
                                        res.get("notes", [])[0]
                                        if res.get("notes") else str(exc)]})
                                self.failed.emit(str(exc))
                                break
                        else:
                            self.paramsApplied.emit(res)
                ok, frame = cap.read(timeout=0.1)
                if not ok or frame is None:
                    if self._stop.is_set():
                        break
                    wait_limit = max(0.5, self._exposure_s * 2.5 + 0.25)
                    if time.monotonic() - last_ok > wait_limit:
                        restarts += 1
                        if restarts <= 2:
                            try:
                                cap.restart_stream()
                                last_ok = time.monotonic()
                                continue
                            except Exception:          # noqa: BLE001
                                pass
                        try:
                            cap = reopen_capture()
                            if cap is None:
                                break
                            last_ok = time.monotonic()
                            restarts = 0
                            self.paramsApplied.emit(
                                {"ok": True, "notes": [
                                    "相机取流中断，已自动重连"]})
                            continue
                        except Exception as exc:   # noqa: BLE001
                            err = str(getattr(cap, "_error", "") or "").strip()
                            self.failed.emit(err or str(exc)
                                             or "相机持续没有新画面（检查是否被其他程序占用或相机断线）")
                            break
                    continue
                if restarts:
                    restarts = 0
                last_ok = time.monotonic()
                now = last_ok
                # 相机预览模式已限制 15fps，这里不再二次节流：两层 15fps
                # 门限叠加会在临界间隔上随机丢帧，表现为画面时不时卡一下。
                last_frame = now
                preview = frame
                if preview.shape[1] > 1280:
                    h = max(1, int(preview.shape[0] * 1280 / preview.shape[1]))
                    preview = cv2.resize(preview, (1280, h),
                                         interpolation=cv2.INTER_AREA)
                brightness = float(preview.mean()) if preview.size else 0.0
                self.frameReady.emit(preview, brightness)
        except Exception as exc:                   # noqa: BLE001
            if not self._stop.is_set():
                self.failed.emit(str(exc))
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:                  # noqa: BLE001
                    pass


class CameraPreviewDialog(QDialog):
    """海康相机实时预览 + 曝光/增益调节。"""

    def __init__(self, settings: dict, *, camera_label: str = "",
                 parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"实时预览 — {camera_label}" if camera_label
                            else "实时预览")
        self.resize(980, 720)
        self.setMinimumSize(720, 520)
        self._settings = dict(settings or {})
        self._preview_settings = dict(self._settings)
        try:
            orig_fps = float(self._settings.get("fps", 0.0) or 0.0)
        except (TypeError, ValueError):
            orig_fps = 0.0
        self._initial_fps = orig_fps if orig_fps > 0 else 15.0
        self._preview_settings["fps"] = self._initial_fps
        self._preview_settings["preview_mode"] = True
        self._preview_settings["trigger_mode"] = "continuous"
        # 预览强制手动曝光：硬件自动曝光在该机型上会 USB 写失败并停流
        self._preview_settings["lock_exposure"] = True
        self._forced_continuous = (
            str(self._settings.get("trigger_mode") or "continuous")
            != "continuous")
        self._initial_exposure = float(
            self._settings.get("exposure_us", 8000.0) or 0.0) or 8000.0
        self._initial_gain = float(self._settings.get("gain_db", 0.0) or 0.0)
        self._exp_min, self._exp_max = 1.0, 1000000.0
        self._exp_abs_max = 1000000.0
        self._fps_min, self._fps_max = 1.0, 80.0
        self._gain_min, self._gain_max = 0.0, 48.0
        self._exp_log = True
        self._ranges_set = False
        self._opened_ok = False
        self._syncing = False
        self._last_exp = self._initial_exposure
        self._last_gain = self._initial_gain
        self._last_fps = self._initial_fps
        self._initial_rgb = []
        for key in ("color_r_gain", "color_g_gain", "color_b_gain"):
            try:
                val = float(self._settings.get(key, 1.0) or 1.0)
            except (TypeError, ValueError):
                val = 1.0
            self._initial_rgb.append(max(0.25, min(4.0, val)))
        self._rgb_syncing = False
        self._result: dict | None = None
        self._worker: _PreviewWorker | None = None
        self._base_note = ""
        self._build()
        self._start()

    # ------------------------------------------------------------ 构建
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        self.view = VideoView("正在打开相机…")
        self.view.setMinimumSize(640, 400)
        root.addWidget(self.view, 1)

        info_row = QHBoxLayout()
        info_row.setSpacing(18)
        self.lbl_info = QLabel("相机：正在打开…")
        self.lbl_info.setProperty("role", "bodySm")
        self.lbl_readback = QLabel("实际：—")
        self.lbl_readback.setProperty("role", "bodySm")
        self.lbl_bright = QLabel("亮度均值 —")
        self.lbl_bright.setProperty("role", "bodySm")
        info_row.addWidget(self.lbl_info)
        info_row.addStretch(1)
        info_row.addWidget(self.lbl_bright)
        info_row.addWidget(self.lbl_readback)
        root.addLayout(info_row)

        self.slider_fps = QSlider(Qt.Horizontal)
        self.sp_fps = QDoubleSpinBox()
        self.sp_fps.setRange(1.0, 80.0)
        self.sp_fps.setDecimals(1)
        self.sp_fps.setSingleStep(1.0)
        self.sp_fps.setSuffix(" fps")
        self.sp_fps.setFixedWidth(90)
        self.sp_fps.setToolTip("预览采集帧率；曝光上限自动按 1 / 帧率 限制")
        self.slider_fps.setRange(0, SLIDER_STEPS)
        self.slider_fps.setMinimumHeight(18)
        self.slider_fps.setStyleSheet(
            "QSlider::groove:horizontal{height:4px;background:#E2E8F0;"
            "border-radius:2px;}QSlider::handle:horizontal{width:12px;"
            f"margin:-4px 0;border-radius:6px;background:{theme.ACCENT};}}")
        init_fps = max(1.0, min(80.0, self._initial_fps))
        self.sp_fps.setValue(init_fps)
        self.slider_fps.setValue(
            _value_to_slider(init_fps, 1.0, 80.0, False))
        self.slider_fps.valueChanged.connect(self._on_fps_slider)
        self.sp_fps.valueChanged.connect(self._on_fps_spin)
        row_fps = QHBoxLayout()
        row_fps.addWidget(QLabel("预览帧率"))
        row_fps.addWidget(self.slider_fps, 1)
        row_fps.addWidget(self.sp_fps)
        root.addLayout(row_fps)

        self.slider_exp = QSlider(Qt.Horizontal)
        self.sp_exposure = QDoubleSpinBox()
        self.sp_exposure.setRange(1.0, 1000000.0)
        self.sp_exposure.setDecimals(1)
        self.sp_exposure.setSuffix(" μs")
        self.sp_exposure.setToolTip("直接输入曝光时间（微秒）；范围按相机实际能力读取")
        self.slider_exp.setRange(0, SLIDER_STEPS)
        self.slider_exp.setMinimumHeight(18)
        self.slider_exp.setStyleSheet(
            "QSlider::groove:horizontal{height:4px;background:#E2E8F0;"
            "border-radius:2px;}QSlider::handle:horizontal{width:12px;"
            f"margin:-4px 0;border-radius:6px;background:{theme.ACCENT};}}")
        self.slider_exp.valueChanged.connect(
            lambda value: self._on_slider_changed("exp", value))
        self.sp_exposure.valueChanged.connect(
            lambda value: self._on_spin_changed("exp", value))
        self.btn_exp_max = QPushButton("最高")
        self.btn_exp_max.setProperty("role", "tool")
        self.btn_exp_max.setToolTip("设为当前预览帧率允许的最大曝光（约 1 / 帧率）")
        self.btn_exp_max.clicked.connect(self._set_exp_to_max)
        self.lbl_exp_limit = QLabel("")
        self.lbl_exp_limit.setProperty("role", "caption")
        row_exp = QHBoxLayout()
        row_exp.addWidget(QLabel("曝光"))
        row_exp.addWidget(self.slider_exp, 1)
        row_exp.addWidget(self.sp_exposure)
        row_exp.addWidget(self.btn_exp_max)
        root.addLayout(row_exp)
        root.addWidget(self.lbl_exp_limit)

        self.slider_gain = QSlider(Qt.Horizontal)
        self.sp_gain = QDoubleSpinBox()
        self.sp_gain.setRange(0.0, 48.0)
        self.sp_gain.setDecimals(1)
        self.sp_gain.setSuffix(" dB")
        self.sp_gain.setToolTip("直接输入增益（dB）；范围按相机实际能力读取")
        self.slider_gain.setRange(0, SLIDER_STEPS)
        self.slider_gain.setMinimumHeight(18)
        self.slider_gain.setStyleSheet(
            "QSlider::groove:horizontal{height:4px;background:#E2E8F0;"
            "border-radius:2px;}QSlider::handle:horizontal{width:12px;"
            f"margin:-4px 0;border-radius:6px;background:{theme.ACCENT};}}")
        self.slider_gain.valueChanged.connect(
            lambda value: self._on_slider_changed("gain", value))
        self.sp_gain.valueChanged.connect(
            lambda value: self._on_spin_changed("gain", value))
        row_gain = QHBoxLayout()
        row_gain.addWidget(QLabel("增益"))
        row_gain.addWidget(self.slider_gain, 1)
        row_gain.addWidget(self.sp_gain)
        root.addLayout(row_gain)

        # RGB 软件配色增益：1.00 不调整；修正白平衡偏色
        self.rgb_sliders = {}
        self.rgb_spins = {}
        row_rgb = QHBoxLayout()
        row_rgb.setSpacing(4)
        row_rgb.addWidget(QLabel("RGB 配色"))
        for idx, name in enumerate(("R", "G", "B")):
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, SLIDER_STEPS)
            slider.setMinimumHeight(18)
            slider.setStyleSheet(
                "QSlider::groove:horizontal{height:4px;background:#E2E8F0;"
                "border-radius:2px;}QSlider::handle:horizontal{width:12px;"
                f"margin:-4px 0;border-radius:6px;background:{theme.ACCENT};}}")
            spin = QDoubleSpinBox()
            spin.setRange(0.25, 4.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.05)
            spin.setSuffix("×")
            spin.setFixedWidth(78)
            spin.setToolTip(
                "软件 RGB 配色增益，1.00=不调整；用于修正画面偏色")
            init = self._initial_rgb[idx]
            slider.setValue(_value_to_slider(init, 0.25, 4.0, True))
            spin.setValue(init)
            slider.valueChanged.connect(
                lambda value, k=name: self._on_rgb_slider(k, value))
            spin.valueChanged.connect(
                lambda value, k=name: self._on_rgb_spin(k, value))
            self.rgb_sliders[name] = slider
            self.rgb_spins[name] = spin
            row_rgb.addWidget(QLabel(name))
            row_rgb.addWidget(slider, 1)
            row_rgb.addWidget(spin)
        root.addLayout(row_rgb)

        self.lbl_note = QLabel("")
        self.lbl_note.setWordWrap(True)
        self.lbl_note.setProperty("role", "caption")
        root.addWidget(self.lbl_note)

        btn_row = QHBoxLayout()
        self.btn_reset = QPushButton("还原当前值")
        self.btn_reset.setProperty("role", "tool")
        self.btn_reset.setEnabled(False)
        self.btn_reset.clicked.connect(self._reset_values)
        btn_row.addWidget(self.btn_reset)
        btn_row.addStretch(1)
        self.btn_apply = QPushButton("应用回工位配置")
        self.btn_apply.setProperty("role", "primary")
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._apply_and_close)
        btn_row.addWidget(self.btn_apply)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)
        self._set_controls_enabled(False)

        self._send_timer = QTimer(self)
        self._send_timer.setSingleShot(True)
        self._send_timer.setInterval(150)
        self._send_timer.timeout.connect(self._send_params)
        self._rgb_timer = QTimer(self)
        self._rgb_timer.setSingleShot(True)
        self._rgb_timer.setInterval(100)
        self._rgb_timer.timeout.connect(self._send_rgb)

    # ------------------------------------------------------------ 启动/收尾
    def _start(self) -> None:
        self._worker = _PreviewWorker(self._preview_settings, self)
        self._worker.opened.connect(self._on_opened)
        self._worker.frameReady.connect(self._on_frame)
        self._worker.paramsApplied.connect(self._on_params_applied)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _stop_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        worker.stop()
        if not worker.wait(3000):
            worker.wait()

    def done(self, result: int) -> None:             # noqa: D102 - QDialog
        self._stop_worker()
        super().done(result)

    def closeEvent(self, event) -> None:             # noqa: N802 - Qt 命名
        self._stop_worker()
        super().closeEvent(event)

    # ------------------------------------------------------------ 控件联动
    def _set_controls_enabled(self, enabled: bool) -> None:
        on = bool(enabled)
        self.slider_exp.setEnabled(on)
        self.sp_exposure.setEnabled(on)
        self.slider_gain.setEnabled(on)
        self.sp_gain.setEnabled(on)
        self.slider_fps.setEnabled(on)
        self.sp_fps.setEnabled(on)
        self.btn_exp_max.setEnabled(on)
        for name in ("R", "G", "B"):
            self.rgb_sliders[name].setEnabled(on)
            self.rgb_spins[name].setEnabled(on)
        self.btn_reset.setEnabled(on)
        self.btn_apply.setEnabled(on)

    def _exp_limit_for_fps(self, fps: float) -> float:
        try:
            f = max(0.1, float(fps))
        except (TypeError, ValueError):
            f = 15.0
        by_fps = math.floor(1_000_000.0 / f * 10.0) / 10.0
        return max(self._exp_min, min(self._exp_abs_max, by_fps))

    def _set_fps_controls(self, value: float) -> None:
        self._syncing = True
        try:
            value = max(self._fps_min, min(self._fps_max, float(value)))
            self.sp_fps.setValue(value)
            self.slider_fps.setValue(_value_to_slider(
                value, self._fps_min, self._fps_max, False))
        finally:
            self._syncing = False

    def _apply_fps_constraints(self) -> None:
        """帧率变化后同步曝光上限：最高曝光 ≈ 1/帧率。"""
        new_max = self._exp_limit_for_fps(self.sp_fps.value())
        old_val = float(self.sp_exposure.value())
        self._exp_max = new_max
        self._exp_log = (self._exp_max / max(self._exp_min, 1e-6)) > 20.0
        val = max(self._exp_min, min(self._exp_max, old_val))
        self._syncing = True
        try:
            self.sp_exposure.setRange(self._exp_min, self._exp_max)
            self.sp_exposure.setValue(val)
            self.slider_exp.setValue(_value_to_slider(
                val, self._exp_min, self._exp_max, self._exp_log))
        finally:
            self._syncing = False
        self.lbl_exp_limit.setText(
            f"当前帧率 {float(self.sp_fps.value()):g} fps 下最高曝光 "
            f"{self._exp_max:.1f} µs")

    def _on_fps_slider(self, pos: int) -> None:
        if self._syncing or not self._ranges_set:
            return
        value = _slider_to_value(pos, self._fps_min, self._fps_max, False)
        self._syncing = True
        try:
            self.sp_fps.setValue(value)
        finally:
            self._syncing = False
        self._apply_fps_constraints()
        self._send_timer.start()

    def _on_fps_spin(self, value: float) -> None:
        if self._syncing or not self._ranges_set:
            return
        self._syncing = True
        try:
            self.slider_fps.setValue(_value_to_slider(
                value, self._fps_min, self._fps_max, False))
        finally:
            self._syncing = False
        self._apply_fps_constraints()
        self._send_timer.start()

    def _set_exp_to_max(self) -> None:
        if not self._ranges_set:
            return
        self._syncing = True
        try:
            self.sp_exposure.setValue(self._exp_max)
            self.slider_exp.setValue(_value_to_slider(
                self._exp_max, self._exp_min, self._exp_max, self._exp_log))
        finally:
            self._syncing = False
        self._send_timer.start()

    def _set_exp_controls(self, value: float) -> None:
        self._syncing = True
        try:
            value = max(self._exp_min, min(self._exp_max, float(value)))
            self.sp_exposure.setValue(value)
            self.slider_exp.setValue(_value_to_slider(
                value, self._exp_min, self._exp_max, self._exp_log))
        finally:
            self._syncing = False

    def _set_gain_controls(self, value: float) -> None:
        self._syncing = True
        try:
            value = max(self._gain_min, min(self._gain_max, float(value)))
            self.sp_gain.setValue(value)
            self.slider_gain.setValue(_value_to_slider(
                value, self._gain_min, self._gain_max, False))
        finally:
            self._syncing = False

    def _on_slider_changed(self, kind: str, value: int) -> None:
        if self._syncing or not self._ranges_set:
            return
        if kind == "exp":
            real = _slider_to_value(value, self._exp_min, self._exp_max,
                                    self._exp_log)
            self._syncing = True
            self.sp_exposure.setValue(real)
            self._syncing = False
        else:
            real = _slider_to_value(value, self._gain_min, self._gain_max, False)
            self._syncing = True
            self.sp_gain.setValue(real)
            self._syncing = False
        self._send_timer.start()

    def _on_spin_changed(self, kind: str, value: float) -> None:
        if self._syncing or not self._ranges_set:
            return
        if kind == "exp":
            self._syncing = True
            self.slider_exp.setValue(_value_to_slider(
                value, self._exp_min, self._exp_max, self._exp_log))
            self._syncing = False
        else:
            self._syncing = True
            self.slider_gain.setValue(_value_to_slider(
                value, self._gain_min, self._gain_max, False))
            self._syncing = False
        self._send_timer.start()

    def _send_params(self) -> None:
        if not self._ranges_set or self._worker is None:
            return
        self._worker.request_params({
            "fps": float(self.sp_fps.value()),
            "exposure_us": float(self.sp_exposure.value()),
            "gain_db": float(self.sp_gain.value()),
        })

    def _on_rgb_slider(self, key: str, pos: int) -> None:
        if self._rgb_syncing or not self._ranges_set:
            return
        self._rgb_syncing = True
        try:
            value = _slider_to_value(pos, 0.25, 4.0, True)
            self.rgb_spins[key].setValue(value)
        finally:
            self._rgb_syncing = False
        self._rgb_timer.start()

    def _on_rgb_spin(self, key: str, value: float) -> None:
        if self._rgb_syncing or not self._ranges_set:
            return
        self._rgb_syncing = True
        try:
            self.rgb_sliders[key].setValue(
                _value_to_slider(value, 0.25, 4.0, True))
        finally:
            self._rgb_syncing = False
        self._rgb_timer.start()

    def _send_rgb(self) -> None:
        if not self._ranges_set or self._worker is None:
            return
        self._worker.request_params({
            "color_r_gain": float(self.rgb_spins["R"].value()),
            "color_g_gain": float(self.rgb_spins["G"].value()),
            "color_b_gain": float(self.rgb_spins["B"].value()),
        })

    def _reset_values(self) -> None:
        if not self._ranges_set:
            return
        self._set_fps_controls(self._initial_fps)
        self._apply_fps_constraints()
        self._set_exp_controls(self._initial_exposure)
        self._set_gain_controls(self._initial_gain)
        self._rgb_syncing = True
        try:
            for idx, name in enumerate(("R", "G", "B")):
                val = self._initial_rgb[idx]
                self.rgb_spins[name].setValue(val)
                self.rgb_sliders[name].setValue(
                    _value_to_slider(val, 0.25, 4.0, True))
        finally:
            self._rgb_syncing = False
        self._send_timer.stop()
        self._send_params()
        self._send_rgb()

    def _apply_and_close(self) -> None:
        if not self._ranges_set:
            return
        exposure_us = float(self.sp_exposure.value())
        result = {
            "fps": float(self.sp_fps.value()),
            "exposure_us": exposure_us,
            "gain_db": float(self.sp_gain.value()),
            "lock_exposure": True,
            "color_r_gain": float(self.rgb_spins["R"].value()),
            "color_g_gain": float(self.rgb_spins["G"].value()),
            "color_b_gain": float(self.rgb_spins["B"].value()),
        }
        self._result = result
        self.accept()

    # ------------------------------------------------------------ 后台信号
    def _on_opened(self, payload: dict) -> None:
        info = payload.get("info") or {}
        ranges = payload.get("ranges") or {}
        model = str(info.get("model") or "海康相机")
        serial = str(info.get("serial") or "")
        w, h = int(info.get("width") or 0), int(info.get("height") or 0)
        fps_actual = float(info.get("fps") or 0.0)
        self.lbl_info.setText(f"{model} · {serial} · {w}×{h}")
        self._opened_ok = True

        exp = ranges.get("exposure_us") or {}
        gain = ranges.get("gain_db") or {}
        fr = ranges.get("frame_rate") or {}
        self._exp_min = float(exp.get("min") or 0.0)
        cam_exp_max = float(exp.get("max") or 0.0)
        if not (cam_exp_max > self._exp_min > 0):
            self._exp_min = 10.0
            cam_exp_max = 1_000_000.0
        # 预览帧率最低 1fps（最高曝光 1 秒），上限取相机/型号 80fps
        self._exp_abs_max = min(cam_exp_max, 1_000_000.0)
        fmax = float(fr.get("max") or 0.0)
        self._fps_min = 1.0
        self._fps_max = 80.0
        if 1.0 < fmax < 80.0:
            self._fps_max = fmax
        self.sp_fps.setRange(self._fps_min, self._fps_max)
        self._gain_min = float(gain.get("min") or 0.0)
        self._gain_max = float(gain.get("max") or 0.0)
        if self._gain_max <= self._gain_min:
            self._gain_min = 0.0
            self._gain_max = 48.0
        self.sp_gain.setRange(self._gain_min, self._gain_max)

        self._last_exp = float(exp.get("cur") or self._initial_exposure)
        self._last_gain = float(gain.get("cur") or self._initial_gain)
        self._last_fps = fps_actual or self._initial_fps
        self._set_fps_controls(self._initial_fps)
        self.sp_exposure.setRange(self._exp_min, self._exp_abs_max)
        self._set_exp_controls(self._initial_exposure)
        self._set_gain_controls(self._initial_gain)
        self._ranges_set = True
        self._apply_fps_constraints()
        self._set_controls_enabled(True)
        camera = info.get("camera") or {}
        base_notes = []
        if self._forced_continuous:
            base_notes.append("预览使用连续采集（原配置不是连续采集，预览不会改配置）")
        base_notes.append("曝光上限按 1/帧率自动限制，可点「最高」一键取该帧率下最大曝光")
        base_notes.extend(list(camera.get("notes") or []))
        self._base_note = "；".join(base_notes)
        self._set_note("")
        self._update_readback(self._last_exp, self._last_gain,
                              self._last_fps)

    def _on_frame(self, frame, brightness: float) -> None:
        self.view.set_frame(frame)
        self.lbl_bright.setText(f"亮度均值 {brightness:.0f}")

    def _on_params_applied(self, res: dict) -> None:
        exp = res.get("exposure_us")
        gain = res.get("gain_db")
        fps = res.get("fps")
        if exp is not None:
            self._last_exp = float(exp)
        if gain is not None:
            self._last_gain = float(gain)
        if fps is not None:
            self._last_fps = float(fps)
        self._update_readback(self._last_exp, self._last_gain,
                              self._last_fps)
        notes = list(res.get("notes") or [])
        self._set_note("；".join(notes) if notes else "")

    def _on_failed(self, message: str) -> None:
        self.view.clear("相机未打开")
        prefix = "预览中断：" if self._opened_ok else "打不开相机："
        self.lbl_info.setText(f"{prefix}{message}")
        if "占用" in message or "打开" in message:
            self._set_note("如主程序正在检测或 MVS 客户端正在使用该相机，请先停止/关闭后重试。")
        else:
            self._set_note(message)
        self._send_timer.stop()
        self._ranges_set = False
        self._set_controls_enabled(False)

    def _set_note(self, text: str) -> None:
        text = str(text or "")
        full = "；".join(x for x in (self._base_note, text) if x)
        self.lbl_note.setText(full)

    def _update_readback(self, exp: float | None, gain: float | None,
                         fps: float | None = None) -> None:
        parts = []
        if exp is not None:
            parts.append(f"曝光 {exp:.1f} µs")
        if gain is not None:
            parts.append(f"增益 {gain:.1f} dB")
        if fps is not None:
            parts.append(f"帧率 {fps:.1f} fps")
        self.lbl_readback.setText("实际：" + (" · ".join(parts) if parts else "—"))

    # ------------------------------------------------------------ 结果
    def values(self) -> dict | None:
        return dict(self._result) if self._result else None

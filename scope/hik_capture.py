"""海康机器人 USB3 Vision 工业相机的采集适配层（MVS SDK）。

对流水线暴露与 ``cv2.VideoCapture`` 相同的最小接口：
``isOpened() / read() / get() / set() / release()``。
实际取帧放在后台线程里：SDK 回调/缓冲队列容易积压旧帧，这里只保留最新一帧，
``read()`` 每调用一次返回一帧新画面（自动丢中间帧），把延迟压在当前帧上。

MVS SDK 运行时（MvCameraControl.dll）与 Python 封装（MvImport）都不随程序打包，
安装 MVS 客户端后按默认路径或环境变量探测；项目也在 ``scope/vendor/MvImport``
保留了一份 Python 封装作为兜底（运行时 DLL 仍需本机安装 MVS）。
"""
from __future__ import annotations

import ctypes
import importlib
import os
import sys
import threading
import time
from ctypes import POINTER, byref, c_ubyte, cast, memset, sizeof
from types import SimpleNamespace

import cv2
import numpy as np


class HikError(RuntimeError):
    """海康相机打开/取流/参数设置失败。"""


class HikSdkUnavailable(HikError):
    """本机没有可用的 MVS SDK 运行时或 Python 封装。"""


_SDK = None
_SDK_LOCK = threading.Lock()
_DLL_HANDLES: list = []


def _hex(ret) -> str:
    return f"0x{int(ret) & 0xFFFFFFFF:08x}"


def _runtime_candidates() -> list[str]:
    """可能包含 MvCameraControl.dll 的目录，按优先级排序。"""
    out: list[str] = []

    def add(path: str) -> None:
        if not path:
            return
        path = os.path.normpath(str(path).strip().strip('"'))
        if path in out:
            return
        if os.path.isfile(os.path.join(path, "MvCameraControl.dll")):
            out.append(path)

    for env in ("GENICAM_GENTL64_PATH", "MVCAM_COMMON_RUNENV", "PATH"):
        for part in os.environ.get(env, "").split(os.pathsep):
            add(part)
    for env in ("ProgramFiles(x86)", "ProgramFiles"):
        base = os.environ.get(env)
        if base:
            add(os.path.join(base, "Common Files", "MVS", "Runtime", "Win64_x64"))
    return out


def _wrapper_parents() -> list[str]:
    """可能包含 MvImport 包的父目录（要把它加入 sys.path 再 import MvImport）。"""
    out: list[str] = []

    def add(path: str) -> None:
        if not path:
            return
        path = os.path.normpath(path)
        if path in out:
            return
        if os.path.isfile(os.path.join(path, "MvImport", "MvCameraControl_class.py")):
            out.append(path)

    for env in ("MVCAM_SDK_PATH", "MVCAM_COMMON_RUNENV"):
        val = os.environ.get(env, "")
        if val:
            add(os.path.join(val, "Samples", "Python"))
            add(val)
    for env in ("ProgramFiles(x86)", "ProgramFiles"):
        base = os.environ.get(env)
        if base:
            add(os.path.join(base, "MVS", "Development", "Samples", "Python"))
    here = os.path.dirname(os.path.abspath(__file__))
    add(os.path.join(here, "vendor"))
    meipass = getattr(sys, "_MEIPASS", "")
    if meipass:
        add(os.path.join(meipass, "scope", "vendor"))
    return out


def _load_sdk():
    """加载 MVS 运行时 DLL 与 Python 封装；失败抛出可读异常。"""
    global _SDK
    with _SDK_LOCK:
        if _SDK is not None:
            return _SDK
        runtimes = _runtime_candidates()
        if not runtimes:
            raise HikSdkUnavailable(
                "未找到海康 MVS 运行时（MvCameraControl.dll）。"
                "请先安装 MVS 客户端，确认 "
                "C:\\Program Files (x86)\\Common Files\\MVS\\Runtime\\Win64_x64 存在。")
        for d in runtimes:
            try:
                _DLL_HANDLES.append(os.add_dll_directory(d))
            except (AttributeError, OSError):
                pass
            if d not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
        parents = _wrapper_parents()
        if not parents:
            raise HikSdkUnavailable(
                "未找到海康 MVS 的 Python 封装（MvImport）。"
                "请安装完整 MVS 客户端，或确认程序目录带有 scope/vendor/MvImport。")
        parent = parents[0]
        if parent not in sys.path:
            sys.path.insert(0, parent)
        try:
            importlib.import_module("MvImport")
            mv_cls = importlib.import_module("MvImport.MvCameraControl_class")
            header = importlib.import_module("MvImport.CameraParams_header")
            const = importlib.import_module("MvImport.CameraParams_const")
            pixel = importlib.import_module("MvImport.PixelType_header")
            errors = importlib.import_module("MvImport.MvErrorDefine_const")
        except Exception as exc:                       # noqa: BLE001
            raise HikSdkUnavailable(f"加载 MVS Python 封装失败：{exc}") from exc
        try:
            mv_cls.MvCamera.MV_CC_Initialize()
        except Exception:                              # noqa: BLE001
            pass
        _SDK = SimpleNamespace(
            MvCamera=mv_cls.MvCamera,
            H=header,
            C=const,
            P=pixel,
            E=errors,
            source=parent,
            runtime=runtimes[0],
        )
        return _SDK


def _decode_char_array(arr) -> str:
    """ctypes char 数组（GBK/UTF-8 都可能）解码为 Python 字符串。"""
    try:
        raw = memoryview(arr).tobytes()
    except TypeError:
        raw = bytes(arr)
    raw = raw.split(b"\x00", 1)[0]
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _enumerate_raw(sdk):
    dev_list = sdk.H.MV_CC_DEVICE_INFO_LIST()
    ret = int(sdk.MvCamera.MV_CC_EnumDevices(sdk.C.MV_USB_DEVICE, dev_list))
    if ret != 0:
        raise HikError(f"枚举海康相机失败（{_hex(ret)}）")
    entries: list[tuple[dict, object]] = []
    for i in range(int(dev_list.nDeviceNum)):
        raw = cast(dev_list.pDeviceInfo[i],
                   POINTER(sdk.H.MV_CC_DEVICE_INFO)).contents
        if int(raw.nTLayerType) != int(sdk.C.MV_USB_DEVICE):
            continue
        info = raw.SpecialInfo.stUsb3VInfo
        meta = {
            "index": len(entries),
            "raw_index": i,
            "model": _decode_char_array(info.chModelName).strip(),
            "serial": _decode_char_array(info.chSerialNumber).strip(),
            "user_name": _decode_char_array(info.chUserDefinedName).strip(),
            "transport": "USB3",
        }
        entries.append((meta, raw))
    return dev_list, entries


def scan_hik_devices() -> list[dict]:
    """枚举所有已连接的 USB3 Vision 海康相机（不打开设备）。"""
    sdk = _load_sdk()
    dev_list, entries = _enumerate_raw(sdk)
    _ = dev_list                                   # 保持底层内存存活到拷贝完成
    return [dict(meta) for meta, _raw in entries]


class HikCapture:
    """海康 USB3 相机 -> OpenCV 风格采集对象。"""

    is_hik = True

    def __init__(self, settings: dict | None = None, *,
                 serial: str = "", index: int | None = None) -> None:
        self.settings = dict(settings or {})
        self._sdk = _load_sdk()
        self._cam = None
        self._opened = False
        self._grabbing = False
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest = None
        self._seq = 0
        self._consumed = 0
        self._error = ""
        self._trigger_mode = "continuous"
        self.width = 0
        self.height = 0
        self.fps = 0.0
        self.serial = ""
        self.model = ""
        self.camera_status: dict = {}

        serial = str(serial or self.settings.get("hik_serial") or "").strip()
        if index is None:
            try:
                index = int(self.settings.get("device_index", 0) or 0)
            except (TypeError, ValueError):
                index = 0
        sdk = self._sdk
        dev_list, entries = _enumerate_raw(sdk)
        chosen = None
        if serial:
            for meta, raw in entries:
                if meta["serial"].lower() == serial.lower():
                    chosen = (meta, raw)
                    break
            if chosen is None:
                found = "、".join(m["serial"] or "(无序列号)" for m, _ in entries)
                raise HikError(
                    f"未找到序列号为 {serial} 的海康相机"
                    + (f"（当前发现：{found}）" if found else "（当前未发现任何相机）"))
        else:
            if not entries:
                raise HikError(
                    "未发现海康 USB3 相机。请检查 USB3 线、电源适配器和驱动，"
                    "并确认相机没有被 MVS 客户端或其他程序占用。")
            if index < 0 or index >= len(entries):
                raise HikError(
                    f"海康相机序号 #{index} 不存在（当前发现 {len(entries)} 台）")
            chosen = entries[index]
        meta, raw = chosen
        self.serial = meta["serial"]
        self.model = meta["model"]
        self.device_meta = meta

        try:
            self._cam = sdk.MvCamera()
            ret = int(self._cam.MV_CC_CreateHandle(raw))
            if ret != 0:
                raise HikError(f"创建相机句柄失败（{_hex(ret)}）")
            ret = int(self._cam.MV_CC_OpenDevice(sdk.C.MV_ACCESS_Exclusive, 0))
            if ret != 0:
                raise HikError(
                    f"打开海康相机失败（{_hex(ret)}）："
                    f"设备可能被 MVS 客户端或其他程序占用")
            self._opened = True
            status = self._configure(self.settings)
            self._start_grabber()
            self.camera_status = status
        except Exception:
            self.release()
            raise

    # ------------------------------------------------------------ CV 风格接口
    def isOpened(self) -> bool:                       # noqa: N802 (cv2 命名)
        return bool(self._opened and self._cam is not None)

    def get(self, prop: int) -> float:                # noqa: N802
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop == cv2.CAP_PROP_FPS:
            return float(self.fps)
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return 0.0
        return 0.0

    def set(self, prop: int, value) -> bool:          # noqa: N802
        # 文件 seek / OpenCV 属性对实时相机无意义；参数走 apply_settings。
        return False

    def getBackendName(self) -> str:                  # noqa: N802
        return "MVS"

    def read(self, timeout: float | None = None):
        """返回最新的下一帧 BGR；超时/断流/释放后返回 (False, None)。

        默认 ``timeout=None`` 与视频文件/OpenCV 相机一样阻塞等待新帧，避免
        引擎把一次临时无帧误判成视频结束；探测预览可传 timeout 秒数。
        """
        if not self.isOpened():
            return False, None
        if self._trigger_mode == "software":
            with self._cond:
                pending = self._latest is not None and self._seq > self._consumed
            if not pending:
                ret = int(self._cam.MV_CC_SetCommandValue("TriggerSoftware"))
                if ret != 0:
                    self._set_error(f"软件触发失败（{_hex(ret)}）")
                    return False, None
        deadline = None if timeout is None else (time.monotonic() + float(timeout))
        with self._cond:
            while self._seq <= self._consumed:
                if self._stop_evt.is_set() or not self._opened:
                    return False, None
                if self._error:
                    return False, None
                if deadline is not None:
                    remain = deadline - time.monotonic()
                    if remain <= 0:
                        return False, None
                    self._cond.wait(min(remain, 0.2))
                else:
                    self._cond.wait(0.2)
            self._consumed = self._seq
            return True, self._latest

    def release(self) -> None:                        # noqa: N802
        with self._cond:
            self._stop_evt.set()
            self._cond.notify_all()
        self._stop_grabber()
        cam = self._cam
        if cam is not None:
            if self._opened:
                try:
                    cam.MV_CC_CloseDevice()
                except Exception:                      # noqa: BLE001
                    pass
            try:
                cam.MV_CC_DestroyHandle()
            except Exception:                          # noqa: BLE001
                pass
        self._cam = None
        self._opened = False
        self._grabbing = False

    # ------------------------------------------------------------ 参数设置
    def apply_settings(self, settings: dict | None) -> dict:
        """重新下发参数并重启取流（运行中也可调用）。"""
        if self._cam is None or not self._opened:
            raise HikError("相机未打开")
        was = self._grabbing
        if was:
            self._stop_grabber()
        self.settings = dict(settings or {})
        status = self._configure(self.settings)
        try:
            self._start_grabber()
        except Exception:
            self.camera_status = status
            raise
        self.camera_status = status
        return status

    def _configure(self, settings: dict) -> dict:
        cam = self._cam
        sdk = self._sdk
        H = sdk.H
        notes: list[str] = []

        def set_enum(key: str, value: int, *, critical: bool = False) -> bool:
            try:
                ret = int(cam.MV_CC_SetEnumValue(key, int(value)))
            except Exception as exc:                   # noqa: BLE001
                ret = -1
                if critical:
                    notes.append(f"{key} 设置异常：{exc}")
                return False
            if ret != 0:
                if critical:
                    notes.append(f"{key} 设置失败（{_hex(ret)}）")
                return False
            return True

        def set_int(key: str, value: int, *, critical: bool = False) -> bool:
            try:
                ret = int(cam.MV_CC_SetIntValueEx(key, int(value)))
            except Exception as exc:                   # noqa: BLE001
                ret = -1
                if critical:
                    notes.append(f"{key} 设置异常：{exc}")
                return False
            if ret != 0:
                if critical:
                    notes.append(f"{key} 设置失败（{_hex(ret)}）")
                return False
            return True

        def set_float(key: str, value: float, *, critical: bool = False) -> bool:
            try:
                ret = int(cam.MV_CC_SetFloatValue(key, float(value)))
            except Exception as exc:                   # noqa: BLE001
                ret = -1
                if critical:
                    notes.append(f"{key} 设置异常：{exc}")
                return False
            if ret != 0:
                if critical:
                    notes.append(f"{key} 设置失败（{_hex(ret)}）")
                return False
            return True

        def set_bool(key: str, value: bool) -> bool:
            try:
                return int(cam.MV_CC_SetBoolValue(key, bool(value))) == 0
            except Exception:                          # noqa: BLE001
                return False

        def get_int(key: str):
            st = H.MVCC_INTVALUE_EX()
            try:
                ret = int(cam.MV_CC_GetIntValueEx(key, st))
            except Exception:                          # noqa: BLE001
                return None
            return int(st.nCurValue) if ret == 0 else None

        def get_float(key: str):
            st = H.MVCC_FLOATVALUE()
            try:
                ret = int(cam.MV_CC_GetFloatValue(key, st))
            except Exception:                          # noqa: BLE001
                return None
            return float(st.fCurValue) if ret == 0 else None

        def get_enum(key: str):
            st = H.MVCC_ENUMVALUE()
            try:
                ret = int(cam.MV_CC_GetEnumValue(key, st))
            except Exception:                          # noqa: BLE001
                return None
            return int(st.nCurValue) if ret == 0 else None

        def _int(settings, key, default=0):
            try:
                return int(settings.get(key, default) or 0)
            except (TypeError, ValueError):
                return default

        def _float(settings, key, default=0.0):
            try:
                return float(settings.get(key, default) or 0.0)
            except (TypeError, ValueError):
                return default

        width = _int(settings, "width", 0)
        height = _int(settings, "height", 0)
        fps = _float(settings, "fps", 0.0)
        lock_exp = bool(settings.get("lock_exposure", True))
        exposure_us = _float(settings, "exposure_us", 0.0)
        gain_db = _float(settings, "gain_db", 0.0)
        lock_wb = bool(settings.get("lock_white_balance", True))
        trigger = str(settings.get("trigger_mode") or "continuous").lower()
        if trigger not in ("continuous", "software", "line0"):
            notes.append(f"未知触发方式 {trigger!r}，按连续采集处理")
            trigger = "continuous"

        # 分辨率：先复位偏移，再设宽高（SDK 对顺序敏感）。
        if width > 0 and height > 0:
            set_int("OffsetX", 0)
            set_int("OffsetY", 0)
            set_int("Width", width, critical=True)
            set_int("Height", height, critical=True)

        if fps > 0:
            set_bool("AcquisitionFrameRateEnable", True)
            set_float("AcquisitionFrameRate", fps, critical=True)

        # 触发
        if trigger == "continuous":
            set_enum("TriggerMode", 0, critical=True)
        else:
            set_enum("TriggerMode", 1, critical=True)
            set_enum("TriggerSource", 7 if trigger == "software" else 0,
                     critical=True)
        self._trigger_mode = trigger

        # 曝光/增益/白平衡
        if lock_exp:
            set_enum("ExposureAuto", 0)
            if exposure_us > 0:
                set_float("ExposureTime", exposure_us, critical=True)
            set_enum("GainAuto", 0)
            set_float("Gain", gain_db, critical=True)
        else:
            set_enum("ExposureAuto", 2)
            set_enum("GainAuto", 0)
            set_float("Gain", gain_db, critical=True)
        set_enum("BalanceWhiteAuto", 0 if lock_wb else 2)
        try:
            cam.MV_CC_SetBayerCvtQuality(1)
        except Exception:                              # noqa: BLE001
            pass

        # 回读实际值
        aw = get_int("Width")
        ah = get_int("Height")
        afps = get_float("ResultingFrameRate")
        if not afps:
            afps = get_float("AcquisitionFrameRate")
        exp_actual = get_float("ExposureTime")
        gain_actual = get_float("Gain")
        auto_exp = get_enum("ExposureAuto")
        auto_wb = get_enum("BalanceWhiteAuto")
        trig_mode = get_enum("TriggerMode")
        trig_src = get_enum("TriggerSource")
        pixel = get_enum("PixelFormat")

        self.width = int(aw or width or 0)
        self.height = int(ah or height or 0)
        self.fps = float(afps or fps or 0.0)

        if width > 0 and aw is not None and abs(int(aw) - width) > 1:
            notes.append(f"宽度请求 {width}，实际 {aw}")
        if height > 0 and ah is not None and abs(int(ah) - height) > 1:
            notes.append(f"高度请求 {height}，实际 {ah}")
        if fps > 0 and afps and abs(float(afps) - fps) > max(0.5, fps * 0.02):
            notes.append(f"帧率请求 {fps:g}，实际 {float(afps):g}")
        if lock_exp:
            if (exposure_us > 0 and exp_actual is not None
                    and abs(float(exp_actual) - exposure_us)
                    > max(1.0, exposure_us * 0.02)):
                notes.append(f"曝光请求 {exposure_us:g} µs，实际 {float(exp_actual):g} µs")
            if auto_exp not in (None, 0):
                notes.append("自动曝光未能关闭")
        if lock_wb and auto_wb not in (None, 0):
            notes.append("白平衡自动模式未能关闭")

        requested = {
            "width": width, "height": height, "fps": fps,
            "lock_exposure": lock_exp, "exposure_us": exposure_us,
            "gain_db": gain_db, "lock_white_balance": lock_wb,
            "trigger_mode": trigger,
        }
        actual = {
            "width": aw, "height": ah, "fps": afps,
            "exposure_us": exp_actual, "gain_db": gain_actual,
            "auto_exposure": auto_exp, "auto_wb": auto_wb,
            "trigger_mode": trig_mode, "trigger_source": trig_src,
            "pixel_format": pixel,
        }
        if trigger == "continuous" and trig_mode not in (None, 0):
            notes.append("触发模式未能切换为连续采集")
        elif trigger != "continuous" and trig_mode not in (None, 1):
            notes.append("触发模式未能切换为触发采集")

        return {
            "source": "hik",
            "requested": requested,
            "actual": actual,
            "applied": True,
            "notes": notes,
            "device": {"serial": self.serial, "model": self.model},
        }

    # ------------------------------------------------------------ 取流线程
    def _start_grabber(self) -> None:
        if self._grabbing or self._cam is None:
            return
        cam = self._cam
        try:
            cam.MV_CC_SetImageNodeNum(1)
        except Exception:                              # noqa: BLE001
            pass
        ret = int(cam.MV_CC_StartGrabbing())
        if ret != 0:
            raise HikError(f"启动取流失败（{_hex(ret)}）")
        self._stop_evt.clear()
        with self._cond:
            self._latest = None
            self._consumed = self._seq
            self._error = ""
        self._grabbing = True
        self._thread = threading.Thread(
            target=self._grab_loop, name=f"hik-{self.serial or 'cam'}",
            daemon=True)
        self._thread.start()

    def _stop_grabber(self) -> None:
        self._stop_evt.set()
        with self._cond:
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive() \
                and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None
        if self._grabbing and self._cam is not None:
            try:
                self._cam.MV_CC_StopGrabbing()
            except Exception:                          # noqa: BLE001
                pass
        self._grabbing = False

    def _set_error(self, message: str) -> None:
        with self._cond:
            self._error = str(message)
            self._cond.notify_all()

    def _grab_loop(self) -> None:
        sdk = self._sdk
        H = sdk.H
        cam = self._cam
        st_frame = H.MV_FRAME_OUT()
        timeout_codes = {0x80000007, 0x8000020C}
        bad = 0
        while not self._stop_evt.is_set():
            memset(byref(st_frame), 0, sizeof(st_frame))
            try:
                ret = int(cam.MV_CC_GetImageBuffer(st_frame, 500))
            except Exception as exc:                   # noqa: BLE001
                self._set_error(f"取帧异常：{exc}")
                break
            if ret != 0:
                if ret in timeout_codes:
                    continue
                bad += 1
                if ret in (0x80000020, 0x80000211) or bad >= 5:
                    self._set_error(f"相机取流失败（{_hex(ret)}）")
                    break
                time.sleep(0.01)
                continue
            bad = 0
            try:
                frame = self._frame_to_bgr(st_frame)
                if frame is not None:
                    with self._cond:
                        self._latest = frame
                        self._seq += 1
                        self._cond.notify_all()
            except Exception as exc:                   # noqa: BLE001
                bad += 1
                if bad >= 5:
                    self._set_error(f"图像转换失败：{exc}")
                    break
            finally:
                try:
                    cam.MV_CC_FreeImageBuffer(st_frame)
                except Exception:                      # noqa: BLE001
                    pass

    def _frame_to_bgr(self, st_frame):
        sdk = self._sdk
        cam = self._cam
        info = st_frame.stFrameInfo
        w = int(info.nWidth)
        h = int(info.nHeight)
        px = int(info.enPixelType)
        nlen = int(info.nFrameLen)
        if not st_frame.pBufAddr or w <= 0 or h <= 0:
            return None
        src_ptr = cast(st_frame.pBufAddr, POINTER(c_ubyte))
        if px == int(sdk.P.PixelType_Gvsp_Mono8):
            if nlen <= 0:
                nlen = w * h
            raw = np.ctypeslib.as_array(src_ptr, shape=(nlen,))
            gray = raw[: w * h].reshape(h, w).copy()
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if px == int(sdk.P.PixelType_Gvsp_BGR8_Packed):
            if nlen <= 0:
                nlen = w * h * 3
            raw = np.ctypeslib.as_array(src_ptr, shape=(nlen,))
            return raw[: w * h * 3].reshape(h, w, 3).copy()
        dst_size = w * h * 3
        dst = (c_ubyte * dst_size)()
        param = sdk.H.MV_CC_PIXEL_CONVERT_PARAM_EX()
        memset(byref(param), 0, sizeof(param))
        param.nWidth = w
        param.nHeight = h
        param.enSrcPixelType = px
        param.pSrcData = src_ptr
        param.nSrcDataLen = nlen
        param.enDstPixelType = int(sdk.P.PixelType_Gvsp_BGR8_Packed)
        param.pDstBuffer = cast(dst, POINTER(c_ubyte))
        param.nDstBufferSize = dst_size
        ret = int(cam.MV_CC_ConvertPixelTypeEx(param))
        if ret != 0:
            raise HikError(
                f"像素格式转换失败（{_hex(ret)}, src=0x{px:x}）")
        out_len = int(param.nDstLen) or dst_size
        out_len = min(out_len, dst_size)
        arr = np.frombuffer(dst, dtype=np.uint8, count=out_len)
        if arr.size >= w * h * 3:
            return arr[: w * h * 3].reshape(h, w, 3)
        raise HikError(f"像素格式转换输出长度异常：{out_len} < {w * h * 3}")


# ---------------------------------------------------------------- 界面探测辅助
def probe_hik_capture(settings: dict | None, *, preview: bool = False,
                      timeout_s: float = 2.0) -> dict:
    """打开一次相机、读参数（可选抓一帧），返回 ``{"info": ..., "frame": ...}``。"""
    cap = None
    try:
        cap = HikCapture(settings)
        info = {
            "ok": True,
            "width": int(cap.width),
            "height": int(cap.height),
            "fps": float(cap.fps),
            "serial": cap.serial,
            "model": cap.model,
            "camera": cap.camera_status,
        }
        frame = None
        if preview:
            ok, frame = cap.read(timeout=timeout_s)
            if not ok:
                info["ok"] = False
                info["error"] = "相机已打开但抓不到画面（检查触发方式/曝光）"
        return {"info": info, "frame": frame}
    except Exception as exc:                           # noqa: BLE001
        return {"info": {"ok": False, "error": str(exc)}, "frame": None}
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:                          # noqa: BLE001
                pass


def probe_hik(settings: dict | None) -> dict:
    """只读参数与分辨率，不取帧。"""
    return probe_hik_capture(settings, preview=False)["info"]


def grab_hik_frame(settings: dict | None, timeout_s: float = 2.0):
    """打开相机抓取一帧 BGR 预览；失败返回 None。"""
    result = probe_hik_capture(settings, preview=True, timeout_s=timeout_s)
    if not (result.get("info") or {}).get("ok"):
        return None
    return result.get("frame")

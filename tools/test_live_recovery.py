"""取流看门狗与界面不误切回引导页的单元/集成测试（无需真实相机）。"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from scope.config import ConfigStore  # noqa: E402
from scope.hik_capture import HikCapture, HikError  # noqa: E402
from scope.pipeline import MonoCapture  # noqa: E402
from app.pages.live import LivePage  # noqa: E402
from app.services.engine import DetectEngine  # noqa: E402


class FakeCap:
    is_hik = True

    def __init__(self) -> None:
        self.restarts = 0

    def restart_stream(self) -> None:
        self.restarts += 1

    def MV_CC_StopGrabbing(self) -> int:  # noqa: N802
        return 0


class FakeViewPipe:
    def __init__(self) -> None:
        self.cap = FakeCap()
        self.cfg = SimpleNamespace(
            camera_settings={"trigger_mode": "continuous"})


class FakeView:
    is_live = True

    def __init__(self) -> None:
        self.pipe = FakeViewPipe()
        self.failed = ""


class FakePipe:
    primary_id = "CAM1"

    def __init__(self) -> None:
        self.views = {"CAM1": FakeView()}
        self.primary = self.views["CAM1"]
        self.reopen_calls = 0
        self.reopen_fail = True

    def reopen_view(self, vid=None):
        self.reopen_calls += 1
        if self.reopen_fail:
            raise RuntimeError("未发现海康 USB3 相机")
        self.views[vid or self.primary_id].failed = ""
        return "hik 已重新连接"


def test_mono_read_timeout() -> None:
    class FakeHik:
        is_hik = True

        def __init__(self) -> None:
            self.got = None

        def read(self, timeout=None):
            self.got = timeout
            return True, np.zeros((4, 6, 3), np.uint8)

    cap = FakeHik()
    mono = MonoCapture(cap)
    ok, frame = mono.read(timeout=0.25)
    assert ok and frame.shape == (4, 6, 3), frame.shape
    assert cap.got == 0.25, cap.got
    print("  MonoCapture.read(timeout) OK")


def test_hik_read_timeout_and_stuck_thread() -> None:
    cap = HikCapture.__new__(HikCapture)
    cap._opened = True
    cap._cam = object()
    cap._trigger_mode = "continuous"
    cap._stop_evt = threading.Event()
    cap._lock = threading.Lock()
    cap._cond = threading.Condition(cap._lock)
    cap._latest = None
    cap._latest_t = 0.0
    cap._seq = 0
    cap._consumed = 0
    cap._error = ""
    t0 = time.monotonic()
    ok, frame = cap.read(timeout=0.06)
    dt = time.monotonic() - t0
    assert not ok and frame is None
    assert 0.04 <= dt < 0.5, dt
    # 错误状态下立刻返回，不再无限等
    cap._error = "相机取流失败"
    t0 = time.monotonic()
    ok, _ = cap.read(timeout=5.0)
    assert not ok and time.monotonic() - t0 < 0.2
    # 旧取流线程卡在 SDK 里时，restart_stream 必须明确拒绝而不是叠加线程
    cap._error = ""
    cap._cam = FakeCap()
    cap._stop_evt = threading.Event()
    cap._lock = threading.Lock()
    cap._cond = threading.Condition(cap._lock)
    cap._sdk_lock = threading.RLock()
    cap._grabbing = True
    cap._thread = SimpleNamespace(is_alive=lambda: True,
                                  join=lambda timeout=0: None)
    try:
        cap.restart_stream()
    except HikError as exc:
        assert "旧取流线程未退出" in str(exc), exc
    else:
        raise AssertionError("stuck grabber must block restart_stream")
    print("  HikCapture timeout / stuck-thread guard OK")


def test_engine_watchdog_ladder() -> None:
    app = QApplication.instance() or QApplication([])
    store = ConfigStore(ROOT / "config")
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP02")
    calib = store.load_calibration("CL01")
    assert station and recipe and calib
    engine = DetectEngine(station, recipe, calib, store.load_app())
    logs: list[str] = []
    engine.logLine.connect(logs.append)
    pipe = FakePipe()
    engine._reset_live_rec(pipe)
    view = pipe.views["CAM1"]

    # 0.5s 内只记录起点，不重启；满 1s 才重启取流
    engine._handle_live_failure(pipe, "CAM1", 100.0)
    engine._handle_live_failure(pipe, "CAM1", 100.5)
    assert view.pipe.cap.restarts == 0 and pipe.reopen_calls == 0
    engine._handle_live_failure(pipe, "CAM1", 101.0)
    assert view.pipe.cap.restarts == 1 and pipe.reopen_calls == 0
    assert any("已重启取流" in s for s in logs), logs
    # 重启后 2s 内仍无画面，不重开；超过 2s 整机重开；失败后继续重试
    engine._handle_live_failure(pipe, "CAM1", 102.0)
    assert pipe.reopen_calls == 0
    engine._handle_live_failure(pipe, "CAM1", 103.1)
    assert pipe.reopen_calls == 1
    assert any("重新打开失败" in s for s in logs), logs
    engine._handle_live_failure(pipe, "CAM1", 105.2)
    assert pipe.reopen_calls == 2
    pipe.reopen_fail = False
    engine._handle_live_failure(pipe, "CAM1", 107.3)
    assert pipe.reopen_calls == 3
    assert any("已重新打开" in s for s in logs), logs
    # 画面回来：清 failed、复位、提示中断时长
    view.failed = "无信号"
    engine._note_live_frame(pipe, "CAM1", 108.5)
    assert view.failed == ""
    assert engine._live_rec["CAM1"]["fail_since"] is None
    assert any("中断 8.5s" in s for s in logs), logs
    # 触发采集下不超时读，避免把等触发误判成断流
    assert engine._live_read_timeout(view) == 0.25
    view.pipe.cfg.camera_settings["trigger_mode"] = "line0"
    assert engine._live_read_timeout(view) is None
    view.is_live = False
    assert engine._live_read_timeout(view) is None
    # 重启取流本身失败时不再等 2s reopen_after，下一轮立即整机重开
    pipe2 = FakePipe()
    bad_cap = SimpleNamespace(is_hik=True,
                              restart_stream=lambda: (_ for _ in ()).throw(
                                  RuntimeError("StartGrabbing 0x80000301")))
    pipe2.views["CAM1"].pipe.cap = bad_cap
    engine._reset_live_rec(pipe2)
    engine._handle_live_failure(pipe2, "CAM1", 200.0)
    engine._handle_live_failure(pipe2, "CAM1", 201.0)
    assert any("立即重新打开相机" in s for s in logs), logs
    engine._handle_live_failure(pipe2, "CAM1", 201.3)
    assert pipe2.reopen_calls == 1, pipe2.reopen_calls
    app.processEvents()
    print("  engine watchdog ladder OK")


def test_live_page_source_label_keeps_video() -> None:
    app = QApplication.instance() or QApplication([])
    live = LivePage()
    live.resize(900, 600)
    live.show_empty_state("摄像头 #0")
    assert not live.is_showing_video()
    live.show_video()
    assert live.is_showing_video()
    # 运行中只更新引导页文字，不能切回“尚未选择视频源”
    live.set_station_source("海康相机 DB3519767")
    assert live.is_showing_video(), "source label must not switch view stack"
    assert "DB3519767" in live.empty_source_label.text()
    # 主窗口 _update_source_label 必须走 set_station_source 而不是 show_empty_state
    from app.main_window import MainWindow
    calls: list[tuple] = []
    dummy = SimpleNamespace(
        _compact_topbar=False, station=object(), _source_desc="",
        source_description=lambda: "摄像头 #0",
        btn_source=SimpleNamespace(setText=lambda t: calls.append(("text", t)),
                                   setToolTip=lambda t: calls.append(("tip", t))),
        live_page=SimpleNamespace(
            set_station_source=lambda s: calls.append(("station", s)),
            show_empty_state=lambda *a: calls.append(("empty", a))))
    MainWindow._update_source_label(dummy)
    assert not any(c[0] == "empty" for c in calls), calls
    assert ("station", "摄像头 #0") in calls, calls
    live.close()
    app.processEvents()
    print("  LivePage / _update_source_label source switch OK")


def main() -> int:
    test_mono_read_timeout()
    test_hik_read_timeout_and_stuck_thread()
    test_engine_watchdog_ladder()
    test_live_page_source_label_keeps_video()
    print("test_live_recovery OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

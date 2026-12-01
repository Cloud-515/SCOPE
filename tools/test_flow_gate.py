"""流向门控纯单测：合成画面，不依赖相机/视频/配置。

覆盖：正常 L→R 两件、方向不符、静止到位、短暂遮挡、叠件、从入口侧退出、
未到位路过、缺基准、性能。
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scope.flow import FlowConfig, FlowGate  # noqa: E402

W, H = 640, 360
WIN = (100, 80, 400, 200)
BG = 90
PRODUCT_W, PRODUCT_H = 160, 100


def make_frame(rects=()):
    frame = np.full((H, W, 3), BG, dtype=np.uint8)
    for x, y, w, h in rects:
        cv2.rectangle(frame, (int(x), int(y)),
                      (int(x + w), int(y + h)), (235, 235, 235), -1)
    return frame


def make_ref(path: Path) -> None:
    x, y, w, h = WIN
    ref = np.full((h, w, 3), BG, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", ref)
    assert ok
    buf.tofile(str(path))


def make_gate(tmp: Path, **over) -> FlowGate:
    ref = tmp / "ref.png"
    make_ref(ref)
    cfg = dict(
        direction="ltr", dir_check="strict", angle_tol_deg=35.0,
        min_travel_px=20.0, arrive_mode="inside", arrive_hold_s=0.0,
        settle_px=6.0, settle_size_px=10.0, arrive_area_ratio=0.12,
        min_area_ratio=0.02, contain_margin_px=4.0, window=WIN,
        ref=str(ref), diff_threshold=12.0, proc_scale=1.0,
        present_frames=2, absent_frames=3, arrive_timeout_s=0.0,
        exit_timeout_s=0.0, double_feed_ratio=0.10,
    )
    cfg.update(over)
    return FlowGate(FlowConfig(**cfg), WIN, ref=str(ref),
                    frame_size=(W, H))


def feed(gate: FlowGate, frames, t0=0.0, dt=0.1):
    events = []
    t = t0
    for rects in frames:
        st = gate.update(make_frame(rects), t)
        if st.event:
            events.append((round(t, 3), st.event, st))
        t += dt
    return events, t


def rect_at(x, y=130):
    return (x, y, PRODUCT_W, PRODUCT_H)


def move_into(xs, repeat=2):
    out = []
    for x in xs:
        for _ in range(repeat):
            out.append([rect_at(x)])
    return out


def move_out(xs, repeat=2):
    out = []
    for x in xs:
        for _ in range(repeat):
            out.append([rect_at(x)])
    return out


def test_normal_two_parts():
    with tempfile.TemporaryDirectory() as td:
        gate = make_gate(Path(td))
        # 进入：从窗左侧外到窗内，完全进入后继续走
        events, t = feed(gate, move_into([30, 60, 90, 120, 150, 180, 210]))
        kinds = [e[1] for e in events]
        assert "arrive" in kinds, kinds
        arrive = next(e for e in events if e[1] == "arrive")
        assert arrive[2].arrived
        # 离开：走到窗右侧外，连续空场
        events2, t = feed(gate, move_out([360, 420, 500]), t0=t)
        events3, t = feed(gate, [[] for _ in range(4)], t0=t)
        kinds2 = [e[1] for e in events2 + events3]
        assert "depart" in kinds2, kinds2
        assert gate.ready
        # 第二件必须重新 arrive
        events4, t = feed(gate, move_into([30, 60, 90, 120, 150, 180, 210]),
                          t0=t)
        assert "arrive" in [e[1] for e in events4], [e[1] for e in events4]
        print("  normal two parts: OK")


def test_wrong_direction_blocks():
    with tempfile.TemporaryDirectory() as td:
        gate = make_gate(Path(td))
        # 配置 L→R，但产品从右侧进入并向左走
        events, _ = feed(gate, move_into([470, 440, 410, 380, 350, 320]))
        kinds = [e[1] for e in events]
        assert "wrong_direction" in kinds, kinds
        assert "arrive" not in kinds, kinds
        assert gate.blocked
        print("  wrong direction: OK")


def test_settle_mode():
    with tempfile.TemporaryDirectory() as td:
        gate = make_gate(Path(td), arrive_mode="settle", arrive_hold_s=0.5)
        # 进入后停在 x=200，保持 0.5s 才应 arrive
        entering = move_into([30, 60, 90, 120, 150, 170])
        events, t = feed(gate, entering, dt=0.1)
        assert "arrive" not in [e[1] for e in events], [e[1] for e in events]
        hold = [[rect_at(200)] for _ in range(6)]
        events2, t = feed(gate, hold, t0=t, dt=0.1)
        kinds = [e[1] for e in events2]
        assert "arrive" in kinds, kinds
        print("  settle mode: OK")


def test_brief_occlusion_no_depart():
    with tempfile.TemporaryDirectory() as td:
        gate = make_gate(Path(td), absent_frames=5)
        events, t = feed(gate, move_into([30, 60, 90, 120, 150, 180, 210]))
        assert "arrive" in [e[1] for e in events]
        # 遮挡 2 帧 < 5，不 depart
        events2, t = feed(gate, [[], []], t0=t)
        assert "depart" not in [e[1] for e in events2]
        events3, t = feed(gate, [[rect_at(210)]], t0=t)
        assert "depart" not in [e[1] for e in events3]
        print("  brief occlusion: OK")


def test_double_feed():
    with tempfile.TemporaryDirectory() as td:
        gate = make_gate(Path(td))
        two = [[(140, 130, PRODUCT_W, PRODUCT_H),
                (330, 130, PRODUCT_W, PRODUCT_H)]] * 6
        events, _ = feed(gate, two)
        kinds = [e[1] for e in events]
        assert "double_feed" in kinds, kinds
        assert "arrive" not in kinds, kinds
        print("  double feed: OK")


def test_exit_wrong_side():
    with tempfile.TemporaryDirectory() as td:
        gate = make_gate(Path(td))
        events, t = feed(gate, move_into([30, 60, 90, 120, 150, 180, 210]))
        assert "arrive" in [e[1] for e in events]
        # 从入口侧退回去
        events2, t = feed(gate, move_out([170, 120, 60, 10]), t0=t)
        events3, t = feed(gate, [[] for _ in range(4)], t0=t)
        depart = [e for e in events2 + events3 if e[1] == "depart"]
        assert depart, [e[1] for e in events2 + events3]
        assert depart[0][2].exit_wrong
        print("  exit wrong side: OK")


def test_pass_by_no_cycle():
    with tempfile.TemporaryDirectory() as td:
        gate = make_gate(Path(td))
        # 只在窗左侧露一半，从不完整进入
        events, _ = feed(gate, [[rect_at(20)], [rect_at(30)], [rect_at(40)],
                                [], [], []])
        kinds = [e[1] for e in events]
        assert "pass_by" in kinds, kinds
        assert "arrive" not in kinds, kinds
        print("  pass by: OK")


def test_no_ref():
    with tempfile.TemporaryDirectory() as td:
        gate = FlowGate(FlowConfig(window=WIN, ref=""), WIN,
                        ref="", frame_size=(W, H))
        st = gate.update(make_frame([]), 0.0)
        assert not gate.ready and st.state == "no_ref"
        print("  no ref: OK")


def test_performance():
    with tempfile.TemporaryDirectory() as td:
        gate = make_gate(Path(td), proc_scale=0.5)
        frame = make_frame([rect_at(210)])
        # 预热
        for i in range(10):
            gate.update(frame, i * 0.05)
        t0 = time.perf_counter()
        n = 1000
        for i in range(n):
            gate.update(frame, 1.0 + i * 0.02)
        ms = (time.perf_counter() - t0) * 1000.0 / n
        assert ms < 3.0, f"gate too slow: {ms:.2f} ms"
        print(f"  performance 640x360: {ms:.2f} ms/frame")


def test_performance_1080p():
    win = (260, 290, 1400, 500)
    with tempfile.TemporaryDirectory() as td:
        ref = Path(td) / "ref.png"
        ok, buf = cv2.imencode(".png", np.full((win[3], win[2], 3), BG,
                                               dtype=np.uint8))
        assert ok
        buf.tofile(str(ref))
        cfg = FlowConfig(window=win, ref=str(ref), proc_scale=0.5,
                         arrive_area_ratio=0.2, min_area_ratio=0.02,
                         present_frames=2, absent_frames=3,
                         arrive_timeout_s=0.0, exit_timeout_s=0.0)
        gate = FlowGate(cfg, win, ref=str(ref), frame_size=(1920, 1080))
        frame = np.full((1080, 1920, 3), BG, dtype=np.uint8)
        cv2.rectangle(frame, (700, 400), (1300, 700), (235, 235, 235), -1)
        for i in range(5):
            gate.update(frame, i * 0.05)
        t0 = time.perf_counter()
        n = 500
        for i in range(n):
            gate.update(frame, 1.0 + i * 0.02)
        ms = (time.perf_counter() - t0) * 1000.0 / n
        assert ms < 3.0, f"gate too slow: {ms:.2f} ms"
        print(f"  performance 1080p: {ms:.2f} ms/frame")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for fn in tests:
        print(fn.__name__)
        fn()
    print("all flow gate tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

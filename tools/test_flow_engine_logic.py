"""流向分件与引擎的事件接线单测：不跑视频，只验状态转换。

覆盖：到位重置/建件、记录建立后打开证据、离开收尾（flow_exit）、
到位但未建记录（漏件报警）、重复到位（叠件）、方向不符不建件。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication

from scope.config import ConfigStore
from scope.flow import FlowConfig, FlowState
from app.services.engine import DetectEngine


class FakePipe:
    def __init__(self):
        self.views = {}
        self.reset_calls = 0

    def reset_cycle(self):
        self.reset_calls += 1


class FakeGate:
    def __init__(self):
        self.cfg = FlowConfig()
        self.window = (10, 20, 300, 200)
        self.last_travel_px = 88.0
        self.last_angle_deg = 12.0
        self.last_area_ratio = 0.61
        self.last_settled = True
        self.last_direction_ok = True
        self._events = [{"t": 1.0, "kind": "arrive", "text": "arrive"}]
        self.reset_called = False

    @property
    def events(self):
        return list(self._events)

    def reset(self):
        self.reset_called = True

    def status(self):
        return {"state": "arrived", "ready": True}


def make_state(**kw) -> FlowState:
    base = dict(time=1.0, state="arrived", ready=True, present=True,
                arrived=True, event="", detail="", area_ratio=0.61,
                direction_ok=True, direction_wrong=False, exit_wrong=False,
                window=(10, 20, 300, 200),
                window_norm=(0.01, 0.02, 0.3, 0.2),
                centroid=(100.0, 120.0), crop=None)
    base.update(kw)
    return FlowState(**base)


def main() -> int:
    app = QCoreApplication(sys.argv[:1])
    store = ConfigStore(ROOT / "config")
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    eng = DetectEngine(station, recipe, calib)
    eng._mode = "flow"
    eng._evidence_enabled = False
    eng._flow_gate = FakeGate()
    pipe = FakePipe()
    eng.pipe = pipe
    alarms: list[dict] = []
    summaries: list[dict] = []
    eng.alarmEvent.connect(lambda ev: alarms.append(dict(ev)))
    eng.cycleAborted.connect(lambda sm: summaries.append(dict(sm)))

    # 1) 到位：重置 + 置 armed，但证据仍关闭（等记录建立）
    eng._apply_flow_state(pipe, make_state(event="arrive"), 1.0)
    assert pipe.reset_calls == 1, pipe.reset_calls
    assert eng._armed and not eng._reset_pending
    assert eng._flow_arrive_t == 1.0
    assert not eng._evidence_enabled
    assert eng._flow_events, eng._flow_events
    print("  arrive -> reset/arm, evidence off: OK")

    # 2) 记录建立：打开证据
    eng._ensure_cycle(SimpleNamespace(time=1.2), [], pipe)
    assert eng._cycle_active
    assert eng._evidence_enabled
    print("  ensure_cycle -> evidence on: OK")

    # 3) 离开：flow_exit 收尾，结果必须是“未完成”而不是“试跑”
    eng._last_state = SimpleNamespace(time=2.0, cycle_time=1.0)
    eng._last_steps = []
    eng._cycle_t0 = 1.0
    eng._flow_arrive_t = 1.0
    eng._flow_events = [{"kind": "arrive", "text": "arrive"}]
    eng._apply_flow_state(pipe, make_state(event="depart", present=False,
                                           arrived=True), 2.0)
    assert summaries, "no cycle summary"
    sm = summaries[-1]
    assert sm["result"] == "incomplete", sm["result"]
    assert sm["detail"] == "flow_exit", sm["detail"]
    assert sm["flow"]["arrive_t"] == 1.0, sm["flow"]
    assert sm["flow"]["depart_t"] == 2.0, sm["flow"]
    assert sm.get("flow_real") is True, sm.get("flow_real")
    assert pipe.reset_calls >= 2
    assert not eng._armed and not eng._evidence_enabled
    assert not eng._cycle_active
    print("  depart -> flow_exit incomplete, reset/evidence off: OK")

    # 4) 到位但从未建立记录：漏件 critical
    alarms.clear()
    eng._apply_flow_state(pipe, make_state(event="depart", present=False,
                                           arrived=True), 3.0)
    assert any(a.get("kind") == "flow_missed_cycle" for a in alarms), alarms
    print("  depart without record -> missed_cycle alarm: OK")

    # 5) 上一件未收尾又来一件：叠件，不重复建件
    eng._cycle_active = True
    eng._cycle_emitted = False
    before = pipe.reset_calls
    alarms.clear()
    eng._apply_flow_state(pipe, make_state(event="arrive"), 4.0)
    assert pipe.reset_calls == before, pipe.reset_calls
    assert any(a.get("kind") == "flow_double_feed" for a in alarms), alarms
    eng._cycle_active = False
    print("  arrive while active -> double_feed: OK")

    # 6) 方向不符：只报警，不 armed
    eng._armed = False
    alarms.clear()
    eng._apply_flow_state(
        pipe, make_state(event="wrong_direction", arrived=False,
                         state="blocked", direction_ok=False,
                         direction_wrong=True,
                         detail="位移与左→右夹角 170°"), 5.0)
    assert not eng._armed
    assert any(a.get("kind") == "flow_wrong_direction" for a in alarms), alarms
    print("  wrong direction -> no arm + alarm: OK")

    print("flow engine logic OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""人工确认工步的最小回归：命令排入 -> _drain_manual -> 全局 FSM 保持 done。

覆盖单相机和多视角（全局 seq 在 pipe.pipe.seq，不能被融合信号覆盖）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication

from scope.config import CameraConfig, ConfigStore
from app.services.engine import DetectEngine, EnginePipeline


def make_engine(store, multi: bool):
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    if multi:
        if calib.view("CAM2") is None:
            calib.add_view("CAM2", "侧视", copy_from="CAM1")
        station.cameras = [
            CameraConfig(id="CAM1", name="俯视", role="primary",
                         source="file", fallback_file="参考视频.mp4"),
            CameraConfig(id="CAM2", name="侧视", role="detail",
                         source="file", fallback_file="参考视频.mp4"),
        ]
        station.sync_primary_camera()
        if recipe.steps:
            recipe.steps[0].views = ["CAM1", "CAM2"]
            recipe.steps[0].fusion = "any"
    pipe = EnginePipeline(station, recipe, calib)
    eng = DetectEngine(station, recipe, calib)
    eng._cycle_active = True
    eng._cycle_t0 = 0.0
    return pipe, eng


def check(store, multi: bool) -> None:
    pipe, eng = make_engine(store, multi)
    seq = pipe.pipe.seq
    sid = recipe_step_id = seq.order[0]
    assert not seq.steps[sid].done
    results: list[dict] = []
    eng.manualConfirmResult.connect(results.append)
    alarms: list[dict] = []
    eng.alarmEvent.connect(alarms.append)
    request_id = eng.confirm_step(
        sid, "现场确认", "张三", "白班",
        operator_id="E001", shift_id="day", reason_code="occluded")
    assert request_id, "confirm_step should return request id"
    eng._drain_manual(pipe, 1.0)
    st = seq.steps[sid]
    print(("multi" if multi else "single"), sid, "manual", st.manual,
          "done", st.done, "status", st.status)
    assert st.manual and st.done and st.status == "ok"
    assert st.manual_by == "张三" and st.manual_by_id == "E001"
    assert st.manual_shift == "白班" and st.manual_shift_id == "day"
    assert st.manual_reason == "现场确认" and st.manual_reason_code == "occluded"
    assert results and results[-1]["ok"] and results[-1]["request_id"] == request_id
    # 一次人工确认只能产生一条报警（主窗口回执不再补发），且文本用步骤名
    confirm_alarms = [a for a in alarms if a.get("kind") == "manual_confirm"]
    assert len(confirm_alarms) == 1, confirm_alarms
    assert st.name in str(confirm_alarms[0].get("text")), confirm_alarms[0]
    # 已完成工步再次确认：必须回执失败，而不是假成功；失败也不进报警
    eng.confirm_step(sid, "重复", "李四")
    eng._drain_manual(pipe, 1.1)
    assert results[-1]["ok"] is False, results[-1]
    assert len([a for a in alarms if a.get("kind") == "manual_confirm"]) == 1
    # 下一帧融合信号即使 done=False，也不能把人工确认覆盖掉
    seq.update(2.0, {sid: {"progress": 0.0, "done": False, "detail": "camera"}})
    assert seq.steps[sid].done and seq.steps[sid].status == "ok"
    # 后续工步应已解锁
    nxt = seq.order[1] if len(seq.order) > 1 else ""
    if nxt:
        print("next", nxt, seq.steps[nxt].status)
    for v in pipe.views.values():
        try:
            v.pipe.cap.release()
        except Exception:
            pass


def main() -> int:
    app = QCoreApplication(sys.argv[:1])
    store = ConfigStore("config")
    check(store, False)
    check(store, True)
    print("manual_confirm OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

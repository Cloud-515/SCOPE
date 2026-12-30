#!/usr/bin/env python
"""标记定位与流水线/吸尘检测器的接线自检（不跑完整工序）。

验证三件事：
1. MarkerToolLocalizer 在合成帧上能出尖端；
2. ScopePipeline._update_marker 能把原始帧尖端映射到矫正图并注入检测器；
3. DustCoverageDetector.set_marker 的 role 门控（off/shadow/gate/primary）
   不会在未启用时产生影响。

用法:
    python tools/_test_marker_integration.py
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scope.marker_tool import Intrinsics, MarkerToolLocalizer, generate_marker  # noqa: E402
from scope.pipeline import ScopePipeline  # noqa: E402

FAILS: list = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def make_scene(w=1280, h=720, f=1000.0, edge_mm=80.0, tip_mm=120.0):
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0, np.zeros(5),
                      calibrated=True, source="selftest")
    rot = np.diag([1.0, -1.0, -1.0])
    t = np.array([40.0, -25.0, 500.0])
    obj = np.array([[-edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, -edge_mm / 2, 0],
                    [-edge_mm / 2, -edge_mm / 2, 0]], np.float32)
    rvec = cv2.Rodrigues(rot)[0]
    quad, _ = cv2.projectPoints(obj, rvec, t.reshape(3, 1),
                                intr.matrix(), intr.dist())
    quad = quad.reshape(4, 2)
    side = 240
    mk = generate_marker("aruco4x4_50", 0, side)
    src = np.float32([[0, 0], [side - 1, 0],
                      [side - 1, side - 1], [0, side - 1]])
    mat = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    img = np.full((h, w), 255, np.uint8)
    warped = cv2.warpPerspective(mk, mat, (w, h), borderValue=255)
    mask = cv2.warpPerspective(np.full((side, side), 255, np.uint8), mat,
                               (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    img[mask > 0] = warped[mask > 0]
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), intr


class FakeVacuum:
    def __init__(self) -> None:
        self.calls = []
        self.role = ""

    def set_marker(self, tip, **kw) -> None:
        self.calls.append((tip, dict(kw)))

    def set_marker_role(self, role) -> None:
        self.role = role


def test_pipeline_glue() -> None:
    print("\n[1] 流水线注入（原始帧 → 矫正图 → set_marker）")
    frame, intr = make_scene()
    settings = {
        "enable": True, "role": "gate", "pose": "single",
        "family": "aruco4x4_50", "id": 0, "edge_mm": 80.0,
        "tip_offset_mm": 120.0, "min_edge_px": 20.0,
        "max_reproj_px": 2.0, "only_active": False,
        "apply_to": ["dust_coverage"],
    }
    loc = MarkerToolLocalizer(settings)
    loc.set_intrinsics(intr)
    pipe = object.__new__(ScopePipeline)
    pipe.marker = loc
    pipe.vacuum = FakeVacuum()
    pipe.roi = SimpleNamespace(H_board=np.eye(3, dtype=np.float64))
    pipe.cfg = SimpleNamespace(marker=settings)
    pipe._frames_seen = 0
    pipe._marker_fail_logged = False
    pipe._marker_loc = None
    pipe._marker_tip_rect = None
    pipe._marker_axis_rect = None

    pipe._update_marker(frame, np.eye(3), {"dust_coverage"})
    check("loc 已记录", pipe._marker_loc is not None
          and pipe._marker_loc.ok)
    check("rect 尖端已注入", pipe._marker_tip_rect is not None,
          str(pipe._marker_tip_rect))
    check("检测器收到 set_marker", len(pipe.vacuum.calls) == 1)
    if pipe.vacuum.calls:
        tip, kw = pipe.vacuum.calls[0]
        check("注入 state=ok", kw.get("state") == "ok", str(kw))
        check("注入 ids=[0]", list(kw.get("ids") or []) == [0], str(kw))
        check("注入尖端非空", tip is not None)
    # 恒等映射时 rect 尖端应等于原始帧尖端
    if pipe._marker_tip_rect is not None and pipe._marker_loc is not None:
        d = float(np.linalg.norm(np.asarray(pipe._marker_tip_rect)
                                 - np.asarray(pipe._marker_loc.tip_px)))
        check("H=I 时坐标一致", d < 1e-6, f"{d:.2e}")

    # 连续丢失超过 hold 帧后 -> 注入 None（前几帧 hold 是设计行为）
    blank = np.full_like(frame, 255)
    for _ in range(int(settings["lost_frames"] if "lost_frames" in settings
                       else 12)):
        pipe._update_marker(blank, np.eye(3), {"dust_coverage"})
    check("丢失超 hold 后注入 None",
          pipe.vacuum.calls[-1][0] is None,
          f"last={pipe.vacuum.calls[-1][0]}")


def test_detector_roles() -> None:
    print("\n[2] 吸尘检测器 role 门控")
    from scope.detectors import DustCoverageDetector

    d = object.__new__(DustCoverageDetector)
    d.marker_role = "off"
    d.marker_conf_min = 0.35
    d._marker_tip_rect = None
    d._marker_ok = False
    d._marker_state = ""
    d._marker_rms = 0.0
    d._marker_ids = []
    d._marker_holding = False
    d.set_marker((100.0, 200.0), conf=0.9, state="ok", ids=[0])
    check("role=off 不生效", not d._marker_ok)
    d.set_marker_role("shadow")
    d.set_marker((100.0, 200.0), conf=0.9, state="ok", ids=[0])
    check("role=shadow 生效但只记录", d._marker_ok)
    d.set_marker_role("gate")
    d.set_marker((100.0, 200.0), conf=0.1, state="ok", ids=[0])
    check("低置信度被拒绝", not d._marker_ok)
    d.set_marker((100.0, 200.0), conf=0.9, state="hold", ids=[0])
    check("hold 仍可用", d._marker_ok)
    d.set_marker(None, conf=0.9, state="lost")
    check("丢失后清空", not d._marker_ok and d._marker_tip_rect is None)
    d.set_marker_role("bogus")
    check("非法 role 归一为 off", d.marker_role == "off")


def test_marker_tip_step() -> None:
    print("\n[3] 电批批头定位工步（marker_tip 信号 / 连续识别时长）")
    from types import SimpleNamespace
    step = SimpleNamespace(
        id="s1", detector="marker_tip", enabled=True,
        params={"hold_s": 0.3, "require_stable": 0},
        complete=SimpleNamespace(mode="threshold", need=1.0))
    pipe = object.__new__(ScopePipeline)
    pipe.plan = [step]
    pipe.assigned_steps = {"s1"}
    pipe.marker = SimpleNamespace(apply_to={"marker_tip"}, role="shadow")
    pipe.cfg = SimpleNamespace(marker={"only_active": True})
    pipe._marker_loc = None
    pipe._marker_step_since = {}

    check("marker_tip 激活时才跑标记定位",
          bool(pipe._marker_applies({"marker_tip"}))
          and not bool(pipe._marker_applies(set())))
    pipe._marker_loc = SimpleNamespace(
        ok=True, state="ok", tip_px=(320.0, 210.0), ids=[0, 1, 2],
        stable=False, reason="")
    s0 = pipe._build_signals([], [], [], 0.0, only_steps={"s1"}, t=10.0)["s1"]
    s1 = pipe._build_signals([], [], [], 0.0, only_steps={"s1"}, t=10.15)["s1"]
    s2 = pipe._build_signals([], [], [], 0.0, only_steps={"s1"}, t=10.3)["s1"]
    check("首帧未直接完成（hold_s=0.3）", not s0["done"])
    check("半程 progress≈0.5", abs(s1["progress"] - 0.5) < 0.05,
          f"{s1['progress']:.3f}")
    check("持续识别到 0.3s 后完成", bool(s2["done"]), str(s2))
    check("detail 带原始帧批头坐标",
          "批头 (320,210) px" in s2["detail"], s2["detail"])
    pipe._marker_loc = SimpleNamespace(
        ok=False, state="lost", tip_px=None, ids=[], stable=False,
        reason="未检测到标记")
    s3 = pipe._build_signals([], [], [], 0.0, only_steps={"s1"}, t=10.5)["s1"]
    check("丢失后进度归零", not s3["done"] and s3["progress"] == 0.0,
          s3["detail"])
    check("detail 说明未识别", "未识别到批头" in s3["detail"], s3["detail"])
    check("丢失后重新计时", "s1" not in pipe._marker_step_since)


def test_recipe_config() -> None:
    print("\n[4] 电批批头识别配方（RP02 + ST01 相机标记配置）")
    from scope.config.store import ConfigStore
    from scope.config.schema import DETECTOR_SPECS
    store = ConfigStore(os.path.join(ROOT, "config"))
    recipe = store.load_recipe("RP02")
    station = store.load_station("ST01")
    calib = store.load_calibration("CL01")
    check("检测方式表含 marker_tip", "marker_tip" in DETECTOR_SPECS)
    check("RP02 存在且含 marker_tip 工步",
          recipe is not None and any(
              s.enabled and s.detector == "marker_tip" for s in recipe.steps))
    if recipe is None or station is None or calib is None:
        return
    errors = [i for i in store.validate(station, recipe, calib)
              if i.level == "error"]
    check("RP02/ST01 配置校验无 error", not errors,
          "; ".join(i.message for i in errors[:3]))
    marker = dict(getattr(station.primary_camera(), "marker", {}) or {})
    check("ST01 相机已启用标记定位", bool(marker.get("enable")))
    check("ST01 标记配置为 45° AprilTag 36h11",
          str(marker.get("family") or "") == "apriltag36h11"
          and str(marker.get("board_file") or "").endswith(
              "driver_crown_board_45deg_apriltag36h11.json"),
          f"{marker.get('family')} / {marker.get('board_file')}")


def main() -> int:
    print(f"OpenCV {cv2.__version__}")
    test_pipeline_glue()
    test_detector_roles()
    test_marker_tip_step()
    test_recipe_config()
    print()
    if FAILS:
        print(f"MARKER INTEGRATION: FAIL ({len(FAILS)} 项)")
        for name in FAILS:
            print(f"  - {name}")
        return 1
    print("MARKER INTEGRATION: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

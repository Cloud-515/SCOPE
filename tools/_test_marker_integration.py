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


def main() -> int:
    print(f"OpenCV {cv2.__version__}")
    test_pipeline_glue()
    test_detector_roles()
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

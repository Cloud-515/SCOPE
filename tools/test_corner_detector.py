"""四角螺丝检测器的单元测试（无视频，合成垫片/螺丝外观）。

覆盖：
1. 负坐标/越界矩形的占比不再恒为 0（左上/左下角的历史 bug）；
2. **进场即已拆**：没有“拆前→拆后”跳变也能判出（现场超时的根因）；
3. 有螺丝→拆掉：稳定变化后判 removed；
4. 遮挡（手压住/画面过暗）不误判；
5. 逐角局部采样（主程序实际路径）；
6. want=installed / want=any；
7. FSM 的 corner_need（4/4 或 3/4）可配置。
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.detectors import CornerShimDetector, _mask_ratio  # noqa: E402
from scope.fsm import ProcessFsm, Step  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

CORNERS = [
    [[10, 10], [50, 10], [50, 50], [10, 50]],
    [[100, 10], [140, 10], [140, 50], [100, 50]],
    [[10, 100], [50, 100], [50, 140], [10, 140]],
    [[100, 100], [140, 100], [140, 140], [100, 140]],
]
PAD = 150


def make_roi() -> RoiConfig:
    data = {
        "video": "", "reference_time": 0.0,
        "frame_size": [960, 540], "rectified_size": [960, 540],
        "roi_main_board": {"quad": [[0, 0], [959, 0], [959, 539], [0, 539]]},
        "roi_corners": [{"name": f"角{i}", "quad": q} for i, q in enumerate(CORNERS)],
        "roi_long_edges": [], "roi_weld_rings": [], "grid": {"rows": 1, "cols": 1},
    }
    return RoiConfig(data)


def make_image(states: list[str], pad: int = PAD) -> np.ndarray:
    """states: screw / hole / dark / none，逐个角画不同外观。"""
    img = np.full((540, 960, 3), 70, np.uint8)
    for kind, q in zip(states, CORNERS):
        x0, y0 = q[0]
        x1, y1 = q[2]
        cv2.rectangle(img, (x0, y0), (x1, y1), (pad, pad, pad), -1)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        if kind == "screw":
            # 亮金属头 + 下方深色投影（参考图“有螺丝”的特征）
            cv2.rectangle(img, (cx - 9, cy - 10), (cx + 9, cy + 10), (232, 232, 232), -1)
            cv2.rectangle(img, (cx - 9, cy + 10), (cx + 9, cy + 16), (55, 55, 55), -1)
        elif kind == "hole":
            # 细白刮痕（参考图“无螺丝”的特征），无投影
            cv2.rectangle(img, (cx - 7, cy - 1), (cx + 7, cy + 1), (225, 225, 225), -1)
        elif kind == "dark":
            cv2.rectangle(img, (x0, y0), (x1, y1), (25, 25, 25), -1)
    return img


def make_det(**kw):
    params = dict(use_ref_view=True, ref_scale=1.0, want="removed",
                  motion_max=1.0, settle_frames=8, confirm=3)
    params.update(kw)
    return CornerShimDetector(make_roi(), **params)


def test_mask_ratio_clamps() -> None:
    mask = np.full((100, 100), 255, np.uint8)
    assert abs(_mask_ratio(mask, (-10, 10, 20, 20)) - 1.0) < 1e-9
    assert abs(_mask_ratio(mask, (95, 95, 20, 20)) - 1.0) < 1e-9
    assert _mask_ratio(mask, (200, 200, 10, 10)) == 0.0


def test_hole_at_start_is_judged() -> None:
    """进场即已拆：没有螺丝→孔的跳变，也必须判出（否则现场必然超时）。"""
    det = make_det()
    hole = make_image(["hole"] * 4)
    for _ in range(4):
        det.update(hole, warmup=True)
    for _ in range(10):
        states = det.update(hole)
    assert all(s.removed and s.done for s in states), "进场即已拆的角没有判出"


def test_screw_then_removed() -> None:
    det = make_det()
    screw = make_image(["screw"] * 4)
    for _ in range(6):
        det.update(screw, warmup=True)
    for _ in range(6):
        det.update(screw)
    assert not any(s.done for s in det.states), "螺丝还在就被判完成"
    hole = make_image(["hole"] * 4)
    for _ in range(10):
        states = det.update(hole)
    assert all(s.removed and s.done for s in states), "拆掉后没有判出 removed/done"


def test_dark_occlusion_not_judged() -> None:
    det = make_det()
    dark = make_image(["dark"] * 4)
    for _ in range(4):
        det.update(dark, warmup=True)
    for _ in range(20):
        states = det.update(dark)
    assert not any(s.done for s in states), "手/工具压住时不应判完成"


def test_update_frame_local_patch() -> None:
    """逐角局部采样（主程序实际走这条路径）。"""
    det = make_det()
    ident = np.eye(3, dtype=np.float64)
    hole = make_image(["hole"] * 4)
    for _ in range(4):
        det.update_frame(hole, ident, warmup=True)
    for _ in range(10):
        states = det.update_frame(hole, ident)
    assert all(s.removed and s.done for s in states), "逐角局部采样没有判出已拆"


def test_want_installed() -> None:
    det = make_det(want="installed")
    hole = make_image(["hole"] * 4)
    for _ in range(4):
        det.update(hole, warmup=True)
    for _ in range(10):
        assert not any(s.done for s in det.states)
    screw = make_image(["screw"] * 4)
    for _ in range(10):
        states = det.update(screw)
    assert all(s.installed and s.done for s in states), "want=installed 没判出装上"


def test_want_any() -> None:
    det = make_det(want="any")
    hole = make_image(["hole"] * 4)
    for _ in range(4):
        det.update(hole, warmup=True)
    screw = make_image(["screw"] * 4)
    for _ in range(10):
        states = det.update(screw)
    assert all(s.done for s in states), "want=any 时状态确认后应完成"


def test_fsm_corner_need() -> None:
    from scope.detectors import CornerState
    corners = [CornerState(f"角{i}", done=(i < 3)) for i in range(4)]
    weld = SimpleNamespace(ratio=0.0, done=False, marked_count=0,
                           states=[0], row_counts=[0])
    vacuum = SimpleNamespace(coverage=0.0, done=False)
    fsm3 = ProcessFsm(corner_need=3)
    st3 = fsm3.update(1.0, corners=corners, edges=[], weld=weld, vacuum=vacuum)
    assert st3.steps[Step.CORNERS].done, "3/4 应完成"
    fsm4 = ProcessFsm(corner_need=4)
    st4 = fsm4.update(1.0, corners=corners, edges=[], weld=weld, vacuum=vacuum)
    assert not st4.steps[Step.CORNERS].done, "4/4 不应完成"


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  OK  {fn.__name__}")
        except Exception as exc:                       # noqa: BLE001
            failed += 1
            print(f" FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

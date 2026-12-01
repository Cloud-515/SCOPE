"""螺丝三态积木的投票锁定 / 相对下降单元测试（无视频）。"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.detector_blocks import DetectContext, ScrewStateBlock  # noqa: E402
from scope.studio_core import Region  # noqa: E402

REGION = Region("r1", "测试螺丝", "g1", [[0, 0], [40, 0], [40, 40], [0, 40]])
RECT = (0, 0, 40, 40)


def make_ctx(img: np.ndarray, t: float) -> DetectContext:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return DetectContext(bgr=img, hsv=hsv, gray=gray, t=t,
                         rects={}, rects_ref={"r1": RECT},
                         regions={"r1": REGION})


def solid(v: int, size=(100, 100)) -> np.ndarray:
    img = np.zeros((size[0], size[1], 3), np.uint8)
    img[:] = (v, v, v)
    return img


def dark_border_bright_center(v_center=200, v_border=140) -> np.ndarray:
    """中心亮、四周稍暗：亮区占比下降，但中心不暗（专测 relative drop）。"""
    img = solid(v_border)
    img[10:30, 10:30] = (v_center, v_center, v_center)
    return img


def make_block(**kw):
    from scope.detector_blocks import make_block as factory
    params = dict(base_frames=5, confirm=6, want="hole",
                  vote_window_s=1.5, vote_need=3,
                  have_ratio=0.35, drop_need=0.12, hole_v=120, hole_ratio=0.18,
                  occlusion_ratio=0.65, v_min=150, s_max=80)
    params.update(kw)
    return factory("screw_state", [REGION], params)


def test_relative_drop_vote_latches() -> None:
    block = make_block()
    white = solid(200)
    t = 0.0
    for _ in range(5):
        block.update(make_ctx(white, t))
        t += 0.05
    assert not block.reached("r1")
    # 中心亮、边缘 140：亮区 0.25，中心暗区 0，但相对基线 1.0 明显下降
    changed = dark_border_bright_center()
    for _ in range(5):
        block.update(make_ctx(changed, t))
        t += 0.05
    assert block.reached("r1"), f"相对下降没有锁定：{block.describe('r1')}"
    assert block.state_of("r1") == ScrewStateBlock.STATE_HOLE
    assert "已锁定" in block.describe("r1")


def test_bright_stays_screw() -> None:
    block = make_block()
    for i in range(5):
        block.update(make_ctx(solid(200), i * 0.05))
    for i in range(5, 15):
        block.update(make_ctx(solid(220), i * 0.05))
    assert not block.reached("r1"), "持续亮金属不应判已拆"
    assert block.state_of("r1") == ScrewStateBlock.STATE_SCREW


def test_vote_is_not_required_consecutive() -> None:
    block = make_block(vote_window_s=2.0, vote_need=3)
    for i in range(5):
        block.update(make_ctx(solid(200), i * 0.05))
    dark = dark_border_bright_center()
    bright = solid(220)
    # 已拆 -> 亮 -> 已拆 -> 亮 -> 已拆：不连续，但同一窗口内累计 3 次
    for j, img in enumerate((dark, bright, dark, bright, dark)):
        block.update(make_ctx(img, 0.25 + j * 0.1))
    assert block.reached("r1"), f"不连续投票没有锁定：{block.describe('r1')}"


def test_latch_survives_after_bright_returns() -> None:
    block = make_block()
    for i in range(5):
        block.update(make_ctx(solid(200), i * 0.05))
    dark = dark_border_bright_center()
    for i in range(5, 8):
        block.update(make_ctx(dark, i * 0.05))
    assert block.reached("r1")
    # 螺丝拆完后孔位反光又变亮：锁定必须保持
    for i in range(8, 20):
        block.update(make_ctx(solid(230), i * 0.05))
    assert block.reached("r1"), "锁定后不应被后续变亮翻转"
    assert block.state_of("r1") == ScrewStateBlock.STATE_HOLE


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

"""渲染原地叠加与启动预热的回归测试（无需相机）。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))

from scope.pipeline import ScopePipeline  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402
from app.services.engine import DetectEngine  # noqa: E402


class _FakeHud:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def draw_overlay(self, out, *a, **k) -> None:
        self.calls.append("overlay")
        out[0, 0] = (1, 2, 3)

    def draw_panel(self, *a, **k) -> None:
        self.calls.append("panel")

    def draw_legend(self, *a, **k) -> None:
        self.calls.append("legend")


def _render_host():
    return SimpleNamespace(
        marker=None, _marker_loc=None, _vac_active=False, show_heat=False,
        hud=_FakeHud(), tracker=None, roi=None,
        sticker=SimpleNamespace(states=[]), vacuum=SimpleNamespace())


def test_render_copy_semantics() -> None:
    host = _render_host()
    frame = np.zeros((16, 24, 3), np.uint8)
    out = ScopePipeline.render(host, frame, None, None, None, None, None,
                               0.0, "", copy=True)
    assert out is not frame and out.shape == frame.shape
    assert out[0, 0].tolist() == [1, 2, 3]
    assert frame[0, 0].tolist() == [0, 0, 0], "默认渲染不能改动输入帧"
    frame2 = np.zeros((16, 24, 3), np.uint8)
    out2 = ScopePipeline.render(host, frame2, None, None, None, None, None,
                                0.0, "", copy=False)
    assert out2 is frame2, "copy=False 应原地绘制、零整帧复制"
    assert frame2[0, 0].tolist() == [1, 2, 3]
    # 只读 / 非连续帧必须自动退回复制
    ro = np.zeros((16, 24, 3), np.uint8)
    ro.flags.writeable = False
    out3 = ScopePipeline.render(host, ro, None, None, None, None, None,
                                0.0, "", copy=False)
    assert out3 is not ro and out3[0, 0].tolist() == [1, 2, 3]
    assert ro[0, 0].tolist() == [0, 0, 0]
    print("  render copy / inplace / read-only fallback OK")


def test_render_copy_guard() -> None:
    def needs(view: str, enabled: bool = True) -> bool:
        host = SimpleNamespace(
            _clip_cfg=SimpleNamespace(enabled=enabled, view=view))
        return DetectEngine._render_needs_copy(host)

    assert needs("canvas", True) is False
    assert needs("raw", True) is True
    assert needs("raw", False) is False
    assert needs("CANVAS", True) is False
    print("  raw clip copy guard OK")


def test_tracker_warmup_preserves_state() -> None:
    rng = np.random.default_rng(7)
    ref = (rng.random((240, 320, 3)) * 255).astype(np.uint8)
    tr = SceneTracker(ref, scale=0.5, model="homography", n_features=120,
                      min_inliers=16, detect_scale=0.5, lost_patience=3,
                      ransac_threshold=2.5)
    before = (tr.matrix.copy(), tr._prev_gray, tr._prev_pts,
              tr.frame_index, tr.fail_streak)
    tr.warmup()
    tr.warmup()
    after = (tr.matrix.copy(), tr._prev_gray, tr._prev_pts,
             tr.frame_index, tr.fail_streak)
    assert np.array_equal(before[0], after[0])
    assert before[1] is None and after[1] is None
    assert before[2] is None and after[2] is None
    assert before[3] == after[3] == 0
    assert before[4] == after[4] == 0
    print("  SceneTracker.warmup keeps state OK")


def main() -> int:
    test_render_copy_semantics()
    test_render_copy_guard()
    test_tracker_warmup_preserves_state()
    print("test_render_optimization OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

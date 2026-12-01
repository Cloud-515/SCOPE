"""多视角解析 / ROI 校验的单元测试（不写真实 config/）。

覆盖：
- step.views=[] 按工位主相机解析（预检与运行时同源）；
- 只校验本次实际使用的视角；
- 添加视角时复制的 ROI 带 copied_from 警告，且 JSON 往返保留；
- main_board / ROI quad 无效时给出清晰错误；
- RoiConfig 对空/短 quad 抛可读 ValueError。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))

from scope.config import (CameraConfig, Calibration, CalibrationView,  # noqa: E402
                          ConfigStore, RoiGroup, RoiQuad, Station,
                          step_view_ids, validate_recipe)
from scope.config.schema import calibration_from_dict, calibration_to_dict  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from app.services.engine import DetectEngine, EngineView  # noqa: E402

QX = [[0, 0], [10, 0], [10, 10], [0, 10]]


def board(name: str = "板") -> RoiGroup:
    return RoiGroup("main_board", "plane",
                    [RoiQuad(name, [[0, 0], [100, 0], [100, 50], [0, 50]])])


def corners(name: str = "左上") -> RoiGroup:
    return RoiGroup("corners", "zones", [RoiQuad(name, QX)])


def make_view(cid: str, groups: list) -> CalibrationView:
    return CalibrationView(camera_id=cid, name=cid, groups=groups,
                           frame_size=(1920, 1080),
                           rectified_size=(1300, 430))


def make_recipe():
    store = ConfigStore(ROOT / "config")
    recipe = store.load_recipe("RP01")
    recipe.steps = [recipe.steps[0]]       # 步骤1 corner_shim，roi_refs=["corners"]
    recipe.steps[0].views = []
    return store, recipe


def issue_texts(issues) -> list:
    return [str(i) for i in issues]


def test_step_view_ids(recipe, calib) -> None:
    step = recipe.steps[0]
    step.views = []
    assert step_view_ids(step, calib, "CAM2") == ["CAM2"]
    assert step_view_ids(step, calib) == ["CAM1"]
    step.views = ["CAM2", "CAM1"]
    assert step_view_ids(step, calib, "CAM9") == ["CAM2", "CAM1"]
    step.views = []
    print("  step_view_ids OK")


def test_primary_resolution(store, recipe, calib) -> None:
    # CAM1 只有 main_board，CAM2 有 main_board + corners
    station = Station(id="ST01", name="test")
    station.cameras = [
        CameraConfig(id="CAM1", name="俯视", role="detail", source="file"),
        CameraConfig(id="CAM2", name="侧视", role="primary", source="file"),
    ]
    station.calibration_id = calib.id
    station.recipe_id = recipe.id
    texts = issue_texts(store.validate(station, recipe, calib))
    assert not any("CAM1" in t and "corners" in t for t in texts), texts
    assert not any("没有 ROI 组 corners" in t for t in texts), texts
    print("  primary CAM2: CAM1 corners not checked")

    station.cameras[0].role = "primary"
    station.cameras[1].role = "detail"
    texts = issue_texts(store.validate(station, recipe, calib))
    assert any("CAM1" in t and "corners" in t for t in texts), texts
    print("  primary CAM1: missing corners reported")


def test_copied_marker(recipe) -> None:
    calib = Calibration(id="T2", name="copy", views=[
        make_view("CAM1", [board(), corners()])])
    view = calib.add_view("CAM2", "side", copy_from="CAM1")
    assert all(g.copied_from == "CAM1" for g in view.groups)

    issues = issue_texts(validate_recipe(recipe, calib, primary_view_id="CAM2"))
    assert any("继承自 CAM1" in t for t in issues), issues
    print("  copied marker warning OK")

    data = calibration_to_dict(calib)
    back = calibration_from_dict(data)
    assert back.view("CAM2").group("corners").copied_from == "CAM1"
    print("  copied_from JSON round-trip OK")


def test_bad_quad(store, recipe) -> None:
    bad = Calibration(id="T3", name="bad", views=[
        make_view("CAM1", [
            RoiGroup("main_board", "plane",
                     [RoiQuad("板", [[0, 0], [10, 0], [10, 10]])]),
            corners(),
        ])])
    station = Station(id="ST01", name="test")
    station.cameras = [CameraConfig(id="CAM1", name="主视角", role="primary")]
    station.calibration_id = bad.id
    station.recipe_id = recipe.id
    texts = issue_texts(store.validate(station, recipe, bad))
    assert any("main_board" in t and "4 个点" in t for t in texts), texts

    try:
        RoiConfig(bad.to_roi_dict("CAM1"))
    except ValueError as exc:
        assert "4 个点" in str(exc), exc
    else:
        raise AssertionError("RoiConfig accepted a 3-point main_board")
    print("  bad quad -> validation + RoiConfig error OK")


def test_empty_group(recipe) -> None:
    calib = Calibration(id="T4", name="empty", views=[
        make_view("CAM1", [board(), RoiGroup("corners", "zones", [])])])
    texts = issue_texts(validate_recipe(recipe, calib, primary_view_id="CAM1"))
    assert any("ROI 组 corners 是空的" in t for t in texts), texts
    print("  empty group reported OK")


def test_zero_step_camera() -> None:
    view = EngineView(id="CAM1", name="侧视", camera=object(),
                      calib_view=object(), pipe=object(), source_desc="",
                      required=True)
    pipe = SimpleNamespace(views={"CAM1": view})
    results = {"CAM1": None}
    assert DetectEngine._views_ready(None, pipe, results) is True
    assert DetectEngine._required_lost(None, pipe, results) == []
    view.assigned_steps = {"s1"}
    assert DetectEngine._views_ready(None, pipe, results) is False
    assert DetectEngine._required_lost(None, pipe, results) == ["CAM1"]
    print("  zero-step required camera does not block OK")


def main() -> int:
    store, recipe = make_recipe()
    calib = Calibration(id="T1", name="test", views=[
        make_view("CAM1", [board()]),
        make_view("CAM2", [board(), corners()]),
    ])
    print("view resolution")
    test_step_view_ids(recipe, calib)
    test_primary_resolution(store, recipe, calib)
    print("copied ROI")
    test_copied_marker(recipe)
    print("bad ROI")
    test_bad_quad(store, recipe)
    test_empty_group(recipe)
    print("zero-step camera")
    test_zero_step_camera()
    print("test_view_resolution OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

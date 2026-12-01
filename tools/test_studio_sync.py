"""配置台 -> 主程序标定 同步的单元测试（不写真实 config/）。"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.config import Calibration, ConfigStore, RoiGroup, RoiQuad  # noqa: E402
from scope.studio_core import StudioConfig  # noqa: E402
from scope.studio_sync import (apply_studio_sync, sync_studio_to_calibration)  # noqa: E402

Q0 = [[0, 0], [10, 0], [10, 10], [0, 10]]


def make_calib() -> Calibration:
    return Calibration(
        id="TX", reference_time=26.4, frame_size=(1920, 1080), rectified_size=(1300, 430),
        groups=[
            RoiGroup("main_board", "plane", [RoiQuad("工件平面", [[1, 1], [9, 1], [9, 9], [1, 9]])]),
            RoiGroup("corners", "zones", [
                RoiQuad("左上螺丝", [[0, 0], [10, 0], [10, 10], [0, 10]]),
                RoiQuad("右上螺丝", [[20, 0], [30, 0], [30, 10], [20, 10]]),
                RoiQuad("左下螺丝", [[0, 20], [10, 20], [10, 30], [0, 30]]),
                RoiQuad("右下螺丝", [[20, 20], [30, 20], [30, 30], [20, 30]]),
            ]),
            RoiGroup("long_edges", "bands", [
                RoiQuad("远长边", [[0, 40], [100, 40], [100, 50], [0, 50]]),
                RoiQuad("近长边", [[0, 60], [100, 60], [100, 70], [0, 70]]),
            ]),
            RoiGroup("weld_rings", "grid", [
                RoiQuad("R0C0", [[0, 80], [10, 80], [10, 90], [0, 90]],
                        {"row": 0, "col": 0, "center": [5, 85], "synthesized": False}),
                RoiQuad("R0C1", [[20, 80], [30, 80], [30, 90], [20, 90]],
                        {"row": 0, "col": 1, "center": [25, 85], "synthesized": False}),
            ], {"rows": 1, "cols": 2}),
        ])


def make_studio() -> StudioConfig:
    s = StudioConfig()
    s.reference_time = 26.4
    g_ring = s.add_group("焊环", "black_line", "g001")
    s.add_region(g_ring.id, [[1, 81], [11, 81], [11, 91], [1, 91]], "焊环 第1行第1列")
    s.add_region(g_ring.id, [[21, 81], [31, 81], [31, 91], [21, 91]], "焊环 第1行第2列")
    g_edge = s.add_group("长边贴纸", "change", "g002")
    s.add_region(g_edge.id, [[0, 41], [100, 41], [100, 51], [0, 51]], "远长边贴纸")
    s.add_region(g_edge.id, [[0, 61], [100, 61], [100, 71], [0, 71]], "近长边贴纸")
    g_corner = s.add_group("四角螺丝", "screw_state", "g004")
    for name, pts in (("左上螺丝", [[1, 1], [11, 1], [11, 11], [1, 11]]),
                      ("右上螺丝", [[21, 1], [31, 1], [31, 11], [21, 11]]),
                      ("左下螺丝", [[1, 21], [11, 21], [11, 31], [1, 31]]),
                      ("右下螺丝", [[21, 21], [31, 21], [31, 31], [21, 31]])):
        s.add_region(g_corner.id, pts, name)
    s.vision.board_quad = [[2, 2], [8, 2], [8, 8], [2, 8]]
    return s


def test_full_mapping() -> None:
    s, c = make_studio(), make_calib()
    rep = sync_studio_to_calibration(s, c)
    assert rep.ok()
    assert rep.updated.get("工件平面") == 1
    assert rep.updated.get("四角") == 4
    assert rep.updated.get("长边") == 2
    assert rep.updated.get("焊环") == 2
    assert c.group("main_board").rois[0].quad == [[2, 2], [8, 2], [8, 8], [2, 8]]
    assert c.group("corners").rois[0].quad == [[1, 1], [11, 1], [11, 11], [1, 11]]
    assert c.group("long_edges").rois[0].quad == [[0, 41], [100, 41], [100, 51], [0, 51]]
    r0 = c.group("weld_rings").rois[0]
    assert r0.quad == [[1, 81], [11, 81], [11, 91], [1, 91]]
    assert r0.extra["center"] == [6.0, 86.0]
    assert r0.extra["row"] == 0 and r0.extra["col"] == 0


def test_second_sync_is_noop() -> None:
    s, c = make_studio(), make_calib()
    sync_studio_to_calibration(s, c)
    rep = sync_studio_to_calibration(s, c)
    assert not rep.updated, rep.updated
    assert not rep.ok()


def test_missing_names_are_skipped_not_crash() -> None:
    s = StudioConfig()
    c = make_calib()
    rep = sync_studio_to_calibration(s, c)
    assert len(rep.skipped) >= 4
    assert not rep.updated


def test_reference_and_frame_size() -> None:
    s, c = make_studio(), make_calib()
    # 参考帧不一致：必须拒绝写几何，不能把不同帧的 ROI 混进标定
    s.reference_time = 30.0
    rep = sync_studio_to_calibration(s, c, frame_size=(1280, 720))
    assert not rep.ok()
    assert any("参考帧时间" in w for w in rep.warnings)
    assert abs(c.reference_time - 26.4) < 1e-9
    assert tuple(c.frame_size) == (1920, 1080)
    # 对齐参考帧后，rectified/frame size 可以同步
    s.reference_time = c.reference_time
    s.rectified_size = [1200, 400]
    rep = sync_studio_to_calibration(s, c, frame_size=(1280, 720))
    assert rep.frame_size_changed and rep.rectified_changed
    assert tuple(c.frame_size) == (1280, 720)
    assert tuple(c.rectified_size) == (1200, 400)


def test_save_with_backup() -> None:
    s, c = make_studio(), make_calib()
    with tempfile.TemporaryDirectory() as td:
        store = ConfigStore(td)
        (store.calib_dir).mkdir(parents=True, exist_ok=True)
        store.save_calibration(c)                      # 第一版
        rep = apply_studio_sync(s, c, store)
        assert rep.ok() and rep.path
        bak = os.path.join(store.calib_dir, "TX.json.bak")
        assert os.path.exists(rep.path) and os.path.exists(bak)
        back = store.load_calibration("TX")
        assert back.group("corners").rois[0].quad == [[1, 1], [11, 1], [11, 11], [1, 11]]


def test_real_config_in_memory() -> None:
    """真实 studio.json / CL01 在内存里映射一遍，不改文件。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    studio_path = os.path.join(root, "config", "studio.json")
    calib_path = os.path.join(root, "config", "calib", "CL01.json")
    if not (os.path.exists(studio_path) and os.path.exists(calib_path)):
        return
    s = StudioConfig.load(studio_path)
    store = ConfigStore(os.path.join(root, "config"))
    c = store.load_calibration("CL01")
    # 真实配置可能正被用户编辑（参考时间/作业区/长边几何都可能变）。
    # 参考帧不一致时同步会拒绝；测试里只在内存里对齐，专门验证映射机制。
    if abs(float(s.reference_time) - float(c.reference_time)) > 1e-3:
        s.reference_time = c.reference_time
    rep = sync_studio_to_calibration(s, c)
    assert isinstance(rep.updated, dict)
    # 改一个焊环再同步
    r = next(x for x in s.regions if x.name == "焊环 第1行第1列")
    r.points = [[300, 331], [362, 334], [359, 379], [295, 376]]
    rep = sync_studio_to_calibration(s, c)
    assert rep.updated.get("焊环") == 1
    assert c.group("weld_rings").rois[0].quad == [[300, 331], [362, 334], [359, 379], [295, 376]]


def test_image_reference_view_sync() -> None:
    s, c = make_studio(), make_calib()
    c.add_view("CAM2", "侧视", copy_from="CAM1")
    s.reference_image = "/tmp/CAM2_ref.png"
    s.reference_time = 0.0          # 图片模式不看参考时间
    rep = sync_studio_to_calibration(s, c, camera_id="CAM2")
    assert rep.reference_changed, rep
    assert c.view("CAM2").reference_image == "/tmp/CAM2_ref.png"
    assert c.view("CAM1").reference_image == ""


def test_image_reference_mismatch_blocks() -> None:
    s, c = make_studio(), make_calib()
    c.add_view("CAM2", "侧视", copy_from="CAM1")
    cam2 = c.view("CAM2")
    cam2.reference_image = "/tmp/CAM2_real.png"
    before = list(cam2.group("corners").rois[0].quad)
    s.reference_image = "/tmp/CAM1_other.png"
    s.reference_time = 0.0
    rep = sync_studio_to_calibration(s, c, camera_id="CAM2")
    assert not rep.ok(), rep.summary()
    assert any("其他视角" in x for x in rep.skipped), rep.skipped
    assert list(cam2.group("corners").rois[0].quad) == before
    assert cam2.reference_image == "/tmp/CAM2_real.png"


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

"""位姿连续性预测、短时预测桥接与预测帧工步口径的回归测试。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scope.marker_tool import (  # noqa: E402
    Intrinsics, MarkerLocalization, MarkerToolLocalizer)
from scope.pipeline import ScopePipeline  # noqa: E402


def make_localizer() -> MarkerToolLocalizer:
    cfg = json.loads((ROOT / "config/stations/ST01.json").read_text(
        encoding="utf-8"))["camera"]["marker"]
    cfg["intrinsics"] = ""
    cfg["hfov_deg"] = 60.0
    loc = MarkerToolLocalizer(cfg, frame_size=(2448, 2048))
    assert loc.enabled, loc.disabled_reason
    return loc


def test_adaptive_continuity() -> None:
    loc = make_localizer()
    R0 = np.eye(3)
    r0 = cv2.Rodrigues(R0)[0]
    t0 = 100.0
    loc._remember_board_pose(r0, np.array([0.0, 0.0, 200.0]), R0, now=t0)
    # 30mm / 33ms = 909mm/s 的真实快速移动：旧固定 8mm 门控会拒绝
    ok1 = loc._accept_board_continuity(
        r0, np.array([30.0, 0.0, 200.0]), R0, True, now=t0 + 0.033)
    assert ok1 is False, "首帧突变应先进入 1/2 待确认"
    assert "位姿跳变待确认" in loc._last_reason_extra
    # 下一帧按同一速度继续到 60mm：应沿着 pending 速度预测后确认通过
    ok2 = loc._accept_board_continuity(
        r0, np.array([60.0, 0.0, 200.0]), R0, True, now=t0 + 0.066)
    assert ok2 is True, loc._last_reason_extra
    # 速度已建立后，下一帧 90mm 直接通过预测轨迹
    ok3 = loc._accept_board_continuity(
        r0, np.array([90.0, 0.0, 200.0]), R0, True, now=t0 + 0.100)
    assert ok3 is True, loc._last_reason_extra
    assert float(loc._board_vel_t[0]) > 500.0, loc._board_vel_t
    # 超出手速上限的离群跳变仍被拒绝
    ok4 = loc._accept_board_continuity(
        r0, np.array([900.0, 0.0, 200.0]), R0, True, now=t0 + 0.133)
    assert ok4 is False
    assert "位姿跳变过大" in loc._last_reason_extra, loc._last_reason_extra
    print("  adaptive continuity + pending prediction OK")


def _rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)],
                     [0, np.sin(a), np.cos(a)]], np.float64)


def test_fast_flip_continuity() -> None:
    loc = make_localizer()
    R0 = np.eye(3)
    t0 = 200.0
    loc._remember_board_pose(cv2.Rodrigues(R0)[0],
                             np.array([0.0, 0.0, 300.0]), R0, now=t0)
    # 翻转 ~20°/25ms = 800°/s，旧的 360°/s 上限会一直卡在待确认
    R1 = _rot_x(20.0)
    ok1 = loc._accept_board_continuity(
        cv2.Rodrigues(R1)[0], np.array([0.0, 0.0, 300.0]), R1, True,
        now=t0 + 0.025)
    assert ok1 is False and "位姿跳变待确认" in loc._last_reason_extra
    R2 = _rot_x(40.0)
    ok2 = loc._accept_board_continuity(
        cv2.Rodrigues(R2)[0], np.array([0.0, 0.0, 300.0]), R2, True,
        now=t0 + 0.050)
    assert ok2 is True, loc._last_reason_extra
    R3 = _rot_x(60.0)
    ok3 = loc._accept_board_continuity(
        cv2.Rodrigues(R3)[0], np.array([0.0, 0.0, 300.0]), R3, True,
        now=t0 + 0.075)
    assert ok3 is True, loc._last_reason_extra
    print("  fast flip (800 deg/s) pending confirmation OK")


def test_hold_prediction_bridge() -> None:
    loc = make_localizer()
    now = time.monotonic()
    R0 = np.eye(3)
    r0 = cv2.Rodrigues(R0)[0]
    loc._board_last_rvec = r0
    loc._board_last_tvec = np.array([0.0, 0.0, 200.0])
    loc._board_last_rotation = R0
    loc._board_last_t = now - 0.05
    loc._board_vel_t = np.array([300.0, 0.0, 0.0])   # 300 mm/s，向右
    loc._board_vel_w = np.zeros(3)
    loc._last_intr = Intrinsics.approximate(2448, 2048, 60.0)
    loc._last_tip = (1224.0, 1024.0)
    loc._last_axis = (1.0, 0.0)
    loc._last_ok_t = now
    loc._lost = 0
    loc._last_pose = None
    loc._last_edge = 30.0
    loc._last_rms = 0.5
    loc._last_ids = [1, 2]
    loc._track_box = (1124.0, 924.0, 1324.0, 1124.0)
    loc._last_track_box_work = (1124.0, 924.0, 1324.0, 1124.0)
    loc._last_origin_work = (1224.0, 1024.0)
    res = loc._lose("未检测到标记")
    assert res.ok and res.state == "hold" and res.holding
    assert res.predicted is True, "有速度时应输出预测位姿"
    assert res.tip_px[0] > 1224.0 + 30.0, res.tip_px
    assert res.axis_px is not None
    assert loc._track_box[0] > 1124.0, "预测应同步外推搜索框"
    # 预测过期后恢复真实丢失，不能无限保持
    loc._last_ok_t = now - 2.0
    res2 = loc._lose("未检测到标记")
    assert not res2.ok and res2.state in ("lost", "fallback")
    assert res2.predicted is False
    assert loc._track_box is None
    print("  hold prediction + ROI box extrapolation + expiry OK")


def test_single_marker_degraded_pose() -> None:
    loc = make_localizer()
    board = loc._board
    intr = Intrinsics.approximate(2448, 2048, 60.0)
    # 真实位姿：Board 位于 1.2m 处、略微倾斜；上一帧位姿有 3° / 15mm 偏差
    Rt = cv2.Rodrigues(np.array([0.3, 0.2, 0.1]))[0] @ _rot_x(180.0)
    tt = np.array([0.0, 0.0, 1200.0])
    Rprev = cv2.Rodrigues(np.array([0.3 + 0.05, 0.2, 0.1]))[0] @ _rot_x(180.0)
    tprev = tt + np.array([15.0, -10.0, 15.0])
    now = time.monotonic()
    loc._remember_board_pose(cv2.Rodrigues(Rprev)[0], tprev, Rprev, now=now)
    # 只保留顶码 ID 0（翻转时实测最常见），投影生成其 4 个角点
    from scope.marker_tool import DetectedMarker
    definition = board.find(0)
    img, _ = cv2.projectPoints(
        np.asarray(definition.corners_mm, np.float32),
        cv2.Rodrigues(Rt)[0], tt.reshape(3, 1), intr.matrix(), intr.dist())
    img = img.reshape(4, 2).astype(np.float32)
    edges = [float(np.linalg.norm(img[(i + 1) % 4] - img[i]))
             for i in range(4)]
    marker = DetectedMarker(
        id=0, corners=img, edge_avg_px=float(np.mean(edges)),
        edge_min_px=float(min(edges)), edge_max_px=float(max(edges)),
        center=(float(img[:, 0].mean()), float(img[:, 1].mean())))
    pose = loc._pose_board_single(
        marker, board, intr, visible={0: marker}, unknown=[], rejected=[])
    assert pose is not None, loc._last_reason_extra
    assert pose.degraded is True and pose.used_ids == [0]
    # 尖端（这里 offset=0，即板原点）应与真实投影一致
    truth, _ = cv2.projectPoints(
        np.float32([[0, 0, 0]]).reshape(1, 1, 3),
        cv2.Rodrigues(Rt)[0], tt.reshape(3, 1), intr.matrix(), intr.dist())
    truth = truth.reshape(2)
    err = float(np.hypot(pose.tip_px[0] - truth[0], pose.tip_px[1] - truth[1]))
    assert err < 8.0, f"single-marker tip error {err:.1f}px"
    # 完全没有历史位姿时不允许单码启始（避免首帧二义性误锁）
    fresh = make_localizer()
    assert fresh._pose_board_single(
        marker, board, intr, visible={0: marker},
        unknown=[], rejected=[]) is None
    print(f"  single-marker degraded pose OK (tip err {err:.2f}px)")


def test_tip_filter_smoothing() -> None:
    loc = make_localizer()
    # 静止噪声：自适应小残差强平滑，输出抖动显著小于输入
    rng = np.random.default_rng(3)
    raw = np.stack([500.0 + rng.normal(0, 3.0, 120),
                    600.0 + rng.normal(0, 3.0, 120)], axis=1)
    out = np.array([loc._filter_tip(p) for p in raw])
    assert np.std(out[20:, 0]) < np.std(raw[20:, 0]) * 0.6, \
        (np.std(out[20:, 0]), np.std(raw[20:, 0]))
    # 匀速快移：自适应大残差提高增益，不能拖尾
    loc2 = make_localizer()
    outs = []
    for k in range(30):
        outs.append(loc2._filter_tip((300.0 + 20.0 * k, 400.0)))
    err = abs(outs[-1][0] - (300.0 + 20.0 * 29))
    assert err < 40.0, f"ramp lag {err:.1f}px"
    # 降级/预测帧禁止硬重置：500px 跳变不会一帧拍过去
    loc3 = make_localizer()
    loc3._filter_tip((100.0, 100.0))
    loc3._filter_tip((101.0, 100.0))
    got = loc3._filter_tip((600.0, 100.0), smooth=0.45, allow_reset=False)
    assert 101.0 < got[0] < 250.0, got
    print("  adaptive tip filter smoothing/ramp/no-reset OK")


def test_single_marker_outlier_rejected() -> None:
    loc = make_localizer()
    board = loc._board
    intr = Intrinsics.approximate(2448, 2048, 60.0)
    Rt = cv2.Rodrigues(np.array([0.3, 0.2, 0.1]))[0] @ _rot_x(180.0)
    tt = np.array([0.0, 0.0, 1200.0])
    loc._remember_board_pose(cv2.Rodrigues(Rt)[0], tt, Rt,
                             now=time.monotonic())
    # 单码角点来自横向偏移 50mm 的位姿：在 mm 容差内但像素跳变 >80px，
    # 应被像素空间门控拒绝，交给预测帧桥接而不是输出跳点
    t_bad = tt + np.array([50.0, 0.0, 0.0])
    definition = board.find(0)
    img, _ = cv2.projectPoints(
        np.asarray(definition.corners_mm, np.float32),
        cv2.Rodrigues(Rt)[0], t_bad.reshape(3, 1), intr.matrix(), intr.dist())
    img = img.reshape(4, 2).astype(np.float32)
    edges = [float(np.linalg.norm(img[(i + 1) % 4] - img[i]))
             for i in range(4)]
    from scope.marker_tool import DetectedMarker
    marker = DetectedMarker(
        id=0, corners=img, edge_avg_px=float(np.mean(edges)),
        edge_min_px=float(min(edges)), edge_max_px=float(max(edges)),
        center=(float(img[:, 0].mean()), float(img[:, 1].mean())))
    pose = loc._pose_board_single(
        marker, board, intr, visible={0: marker}, unknown=[], rejected=[])
    assert pose is None, "single-marker pixel outlier must be rejected"
    assert "偏离预测" in loc._last_reason_extra, loc._last_reason_extra
    print("  single-marker pixel outlier gate OK")


def test_predicted_not_count_for_step_done() -> None:
    step = SimpleNamespace(
        id="s1", detector="marker_tip",
        params={"hold_s": 0.3, "require_stable": 0},
        complete=SimpleNamespace(mode="threshold", need=1.0))
    host = SimpleNamespace(plan=[step], _marker_loc=None,
                           _marker_step_since={})
    pred = MarkerLocalization(ok=True, state="hold", tip_px=(10.0, 20.0),
                              ids=[1, 2], holding=True, predicted=True)
    host._marker_loc = pred
    out = ScopePipeline._build_signals(
        host, [], [], [], 0.0, only_steps={"s1"}, t=1.0)
    assert out["s1"]["progress"] == 0.0 and not out["s1"]["done"]
    out = ScopePipeline._build_signals(
        host, [], [], [], 0.0, only_steps={"s1"}, t=1.5)
    assert out["s1"]["progress"] >= 0.99
    assert out["s1"]["done"] is False, "只有预测帧时不能判工步完成"
    assert "预测" in out["s1"]["detail"], out["s1"]["detail"]
    real = MarkerLocalization(ok=True, state="ok", tip_px=(10.0, 20.0),
                              ids=[1, 2], predicted=False)
    host._marker_loc = real
    out = ScopePipeline._build_signals(
        host, [], [], [], 0.0, only_steps={"s1"}, t=1.52)
    assert out["s1"]["done"] is True, "真实检出帧到达后可按已驻留时间完成"
    # 单码降级帧同样不能单独判完成，但保留驻留进度并标注单码
    host._marker_step_since.clear()
    deg = MarkerLocalization(ok=True, state="ok", tip_px=(10.0, 20.0),
                             ids=[0], degraded=True)
    host._marker_loc = deg
    out = ScopePipeline._build_signals(
        host, [], [], [], 0.0, only_steps={"s1"}, t=2.0)
    out = ScopePipeline._build_signals(
        host, [], [], [], 0.0, only_steps={"s1"}, t=2.5)
    assert out["s1"]["done"] is False and "单码" in out["s1"]["detail"]
    host._marker_loc = real
    out = ScopePipeline._build_signals(
        host, [], [], [], 0.0, only_steps={"s1"}, t=2.52)
    assert out["s1"]["done"] is True
    print("  predicted frame does not complete marker_tip step OK")


def test_st01_config() -> None:
    cfg = json.loads((ROOT / "config/stations/ST01.json").read_text(
        encoding="utf-8"))
    for cam in [cfg["camera"]] + list(cfg.get("cameras") or []):
        m = cam["marker"]
        assert float(m["hold_seconds"]) >= 0.25, m
        assert int(m["search_stride"]) == 1, m
    print("  ST01 hold_seconds/search_stride config OK")


def main() -> int:
    test_adaptive_continuity()
    test_fast_flip_continuity()
    test_hold_prediction_bridge()
    test_single_marker_degraded_pose()
    test_tip_filter_smoothing()
    test_single_marker_outlier_rejected()
    test_predicted_not_count_for_step_done()
    test_st01_config()
    print("test_marker_prediction OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

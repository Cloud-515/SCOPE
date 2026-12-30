#!/usr/bin/env python
"""标记定位自检（移植自 E:\\c#code\\ArUcoAprilTag\\SelfTest.cs）。

不开相机、不读视频，全部用合成图验证：
检测、单标记位姿、尖端、重投影、透视、AprilTag、环绕 Board 联合 PnP、
异常标记剔除、丢失保持、空白画面、内参文件缩放、标记 PNG 生成、
尖端停留计时（识别中断保持）、纯 roll 稳定与 Board 连续性。

用法:
    python tools/_test_marker_tool.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scope.marker_tool import (  # noqa: E402
    CornerObservation, DetectedMarker, Intrinsics, MarkerToolLocalizer,
    PoseSample, PoseStabilizer, TipDwellTracker, ToolBoard, ToolBoardMarker,
    _CornerSmoother, build_board,
    family_info, generate_marker, is_top_facing_corners,
    marker_normal, marker_with_quiet_zone, validate_board,
)

OUT = os.path.join(ROOT, "out", "marker_selftest")
FAILS: list = []


# ------------------------------------------------------------------ 小工具
def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float64)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float64)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye = np.asarray(eye, np.float64)
    target = np.asarray(target, np.float64)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, np.float64), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rot = np.stack([x, y, z], axis=0)
    return rot, -rot @ eye


def project(intr: Intrinsics, rot, t, pts):
    rvec = cv2.Rodrigues(np.asarray(rot, np.float64))[0]
    px, _ = cv2.projectPoints(np.asarray(pts, np.float32).reshape(-1, 1, 3),
                              rvec, np.asarray(t, np.float64).reshape(3, 1),
                              intr.matrix(), intr.dist())
    return px.reshape(-1, 2)


def paint(scene, family, marker_id, quad):
    quad = np.asarray(quad, np.float32).reshape(4, 2)
    # 源图按投影边长 2 倍生成：太小会有明显重采样偏置，太大纯属浪费。
    edge_px = float(np.mean([np.linalg.norm(quad[(i + 1) % 4] - quad[i])
                             for i in range(4)]))
    side = int(np.clip(edge_px * 2.0, 160, 1200))
    img = generate_marker(family, marker_id, side)
    src = np.float32([[0, 0], [side - 1, 0],
                      [side - 1, side - 1], [0, side - 1]])
    mat = cv2.getPerspectiveTransform(src, quad)
    h, w = scene.shape[:2]
    warped = cv2.warpPerspective(img, mat, (w, h), flags=cv2.INTER_LINEAR,
                                 borderValue=255)
    mask = cv2.warpPerspective(np.full((side, side), 255, np.uint8), mat,
                               (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    scene[mask > 0] = warped[mask > 0]
    return scene


def check(name: str, cond: bool, detail: str = "") -> None:
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def rot_error_deg(a, b) -> float:
    c = (np.trace(np.asarray(a).T @ np.asarray(b)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def make_localizer(intr, **kw) -> MarkerToolLocalizer:
    settings = {
        "enable": True, "role": "shadow", "pose": "single",
        "family": "aruco4x4_50", "id": 0, "edge_mm": 80.0,
        "tip_offset_mm": 120.0, "min_edge_px": 20.0,
        "max_reproj_px": 2.0, "conf_min": 0.30,
        "lost_frames": 5, "fallback_after": 8,
    }
    settings.update(kw)
    loc = MarkerToolLocalizer(settings)
    loc.set_intrinsics(intr)
    return loc


# ------------------------------------------------------------------ 测试
def test_single_frontal(tmp: str) -> None:
    print("\n[1] 单标记正面位姿 / 尖端 / 重投影")
    w, h, f = 1280, 720, 1000.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0,
                      np.zeros(5), calibrated=True, source="selftest")
    edge_mm, tip_mm = 80.0, 120.0
    rot = rot_x(np.pi)
    t = np.array([40.0, -25.0, 500.0])
    obj = np.array([[-edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, -edge_mm / 2, 0],
                    [-edge_mm / 2, -edge_mm / 2, 0]], np.float32)
    quad = project(intr, rot, t, obj)
    scene = np.full((h, w), 255, np.uint8)
    paint(scene, "aruco4x4_50", 0, quad)
    bgr = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)

    loc = make_localizer(intr, tip_offset_mm=tip_mm)
    res = loc.locate(bgr)
    check("检测到 ID 0", bool(res.ok and 0 in res.ids), f"ids={res.ids}")
    if not res.ok:
        return
    expect_edge = f * edge_mm / t[2]
    check("像素边长", abs(res.edge_px - expect_edge) < 3.0,
          f"{res.edge_px:.1f}px vs {expect_edge:.1f}px")
    check("重投影 RMS < 0.5px", res.rms_px < 0.5, f"{res.rms_px:.3f}px")
    check("R 误差 < 0.5°", rot_error_deg(res.pose.rotation, rot) < 0.5,
          f"{rot_error_deg(res.pose.rotation, rot):.3f}°")
    terr = float(np.linalg.norm(res.pose.tvec - t))
    # 合成图重采样 + 角点亚像素有 ~0.5px 偏置；500mm 处 4mm 即 0.8%
    check("t 误差 < 4mm", terr < 4.0, f"{terr:.2f}mm")
    tip_true = project(intr, np.eye(3), np.zeros(3),
                       (rot @ np.array([0, 0, -tip_mm]) + t).reshape(1, 3))[0]
    tip_err = float(np.linalg.norm(np.asarray(res.tip_px) - tip_true))
    check("尖端误差 < 2px", tip_err < 2.0,
          f"{tip_err:.2f}px tip={res.tip_px} true={np.round(tip_true, 1)}")
    # R ≈ diag(1,-1,-1)
    expect_r = np.diag([1.0, -1.0, -1.0])
    check("正面平行 R≈diag(1,-1,-1)",
          rot_error_deg(res.pose.rotation, expect_r) < 1.0,
          f"{rot_error_deg(res.pose.rotation, expect_r):.3f}°")
    _save(os.path.join(OUT, "single_frontal.png"), bgr, loc, res)


def test_single_perspective(tmp: str) -> None:
    print("\n[2] 单标记透视位姿")
    w, h, f = 1280, 720, 1000.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0,
                      np.zeros(5), calibrated=True, source="selftest")
    edge_mm = 80.0
    rot = rot_x(np.pi) @ rot_y(0.25) @ rot_z(0.15)
    t = np.array([-30.0, 30.0, 480.0])
    obj = np.array([[-edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, -edge_mm / 2, 0],
                    [-edge_mm / 2, -edge_mm / 2, 0]], np.float32)
    quad = project(intr, rot, t, obj)
    scene = np.full((h, w), 255, np.uint8)
    paint(scene, "aruco4x4_50", 0, quad)
    bgr = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
    loc = make_localizer(intr)
    res = loc.locate(bgr)
    check("检测到位姿", bool(res.ok), res.reason)
    if not res.ok:
        return
    check("R 误差 < 1.0°", rot_error_deg(res.pose.rotation, rot) < 1.0,
          f"{rot_error_deg(res.pose.rotation, rot):.3f}°")
    terr = float(np.linalg.norm(res.pose.tvec - t))
    check("t 误差 < 6mm", terr < 6.0, f"{terr:.2f}mm")
    _save(os.path.join(OUT, "single_perspective.png"), bgr, loc, res)


def test_apriltag(tmp: str) -> None:
    print("\n[3] AprilTag 36h11")
    w, h, f = 1280, 720, 1000.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0,
                      np.zeros(5), calibrated=True, source="selftest")
    edge_mm = 80.0
    rot = rot_x(np.pi) @ rot_y(0.12)
    t = np.array([0.0, 0.0, 450.0])
    obj = np.array([[-edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, -edge_mm / 2, 0],
                    [-edge_mm / 2, -edge_mm / 2, 0]], np.float32)
    quad = project(intr, rot, t, obj)
    scene = np.full((h, w), 255, np.uint8)
    paint(scene, "apriltag36h11", 3, quad)
    bgr = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
    loc = make_localizer(intr, family="apriltag36h11", id=3,
                         edge_mm=edge_mm, tip_offset_mm=0.0)
    res = loc.locate(bgr)
    check("检测到 tag36h11 ID 3", bool(res.ok and 3 in res.ids), res.reason)
    if res.ok:
        check("R 误差 < 1.0°", rot_error_deg(res.pose.rotation, rot) < 1.0,
              f"{rot_error_deg(res.pose.rotation, rot):.3f}°")


def _board_scene(intr, board: ToolBoard, rot, t):
    w, h = intr.width, intr.height
    scene = np.full((h, w), 255, np.uint8)
    truth = {}
    for m in board.markers:
        quad = project(intr, rot, t, m.corners_mm)
        truth[int(m.id)] = quad
        area = abs(cv2.contourArea(np.asarray(quad, np.float32)))
        if area >= 120:
            paint(scene, "aruco4x4_50", int(m.id), quad)
    return cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR), truth


def test_board(tmp: str) -> None:
    print("\n[4] 环绕 Board 联合 PnP")
    w, h, f = 1920, 1080, 1663.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0,
                      np.zeros(5), calibrated=True, source="selftest")
    board = build_board(6, 20.0, 100.0, 12.0, "aruco4x4_50")
    board_path = os.path.join(tmp, "toolboard_selftest.json")
    board.save(board_path)
    tilt = np.radians(30.0)
    eye = np.array([700 * np.sin(tilt), 0.0, 700 * np.cos(tilt)])
    rot, t = look_at(eye, (0.0, 0.0, 80.0))
    bgr, _ = _board_scene(intr, board, rot, t)

    loc = make_localizer(intr, pose="board", board_file=board_path,
                         edge_mm=0.0, tip_offset_mm=0.0,
                         min_edge_px=18.0, board_confirm_hits=0)
    res = loc.locate(bgr)
    check("Board 出位姿", bool(res.ok), res.reason)
    if not res.ok:
        _save(os.path.join(OUT, "board_failed.png"), bgr, loc, res)
        return
    check("使用标记数 >= 2", len(res.pose.used_ids) >= 2,
          f"used={res.pose.used_ids} visible={res.pose.visible_ids}")
    check("联合 RMS < 1.5px", res.rms_px < 1.5, f"{res.rms_px:.3f}px")
    check("R 误差 < 1.5°", rot_error_deg(res.pose.rotation, rot) < 1.5,
          f"{rot_error_deg(res.pose.rotation, rot):.3f}°")
    # 底部中心（工具原点）在相机坐标里就是 t；不是相机原点。
    tip_true = project(intr, np.eye(3), np.zeros(3), [t])[0]
    tip_err = float(np.linalg.norm(np.asarray(res.tip_px) - tip_true))
    check("底部中心误差 < 5px", tip_err < 5.0, f"{tip_err:.2f}px")
    _save(os.path.join(OUT, "board.png"), bgr, loc, res)

    # 异常标记剔除：把某一个可见标记的角点整体平移 14px
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    det = loc._detect(gray)
    check("重检测到 >= 2 个标记", len(det) >= 2, f"{len(det)} 个")
    if len(det) >= 2:
        bad = det[0]
        bad.corners = bad.corners + np.array([14.0, 10.0], np.float32)
        pose = loc._pose_board(det, intr)
        check("剔除异常标记", pose is not None and int(bad.id) in pose.rejected_ids,
              f"rejected={pose.rejected_ids if pose else None}")


def test_roi_tracking(tmp: str) -> None:
    print("\n[5] ROI 跟踪 / 跳变重捕获")
    w, h, f = 1280, 720, 1000.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0,
                      np.zeros(5), calibrated=True, source="selftest")
    edge_mm, tip_mm = 80.0, 120.0
    rot = rot_x(np.pi)
    obj = np.array([[-edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, -edge_mm / 2, 0],
                    [-edge_mm / 2, -edge_mm / 2, 0]], np.float32)
    loc = make_localizer(intr, edge_mm=edge_mm, tip_offset_mm=tip_mm,
                         search_stride=2, roi_miss_limit=2)

    def render(tx):
        t = np.array([tx, 0.0, 500.0])
        quad = project(intr, rot, t, obj)
        scene = np.full((h, w), 255, np.uint8)
        paint(scene, "aruco4x4_50", 0, quad)
        tip_true = project(intr, np.eye(3), np.zeros(3),
                           (rot @ np.array([0, 0, -tip_mm]) + t).reshape(1, 3))[0]
        return cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR), tip_true

    errs = []
    html = []
    for i in range(20):
        tx = -100.0 + i * 10.0
        bgr, tip_true = render(tx)
        res = loc.locate(bgr, i)
        html.append(res.state)
        if res.ok:
            errs.append(float(np.linalg.norm(np.asarray(res.tip_px) - tip_true)))
    check("连续移动全程 ok", len(errs) == 20,
          f"{len(errs)}/20 states={sorted(set(html))}")
    if errs:
        check("ROI 跟踪尖端中位 < 2px",
              float(np.median(errs)) < 2.0, f"{np.median(errs):.2f}px")
        check("ROI 跟踪尖端最大 < 4px", max(errs) < 4.0, f"{max(errs):.2f}px")

    # 单帧跳 500px：ROI 丢失 -> 全图搜索重捕获
    bgr, tip_true = render(250.0)
    recovered = None
    for i in range(20, 30):
        res = loc.locate(bgr, i)
        if res.ok and res.state == "ok" and res.tip_px is not None:
            e = float(np.linalg.norm(np.asarray(res.tip_px) - tip_true))
            if e < 5.0 and recovered is None:
                recovered = i - 20
    check("跳变后 6 帧内重捕获", recovered is not None and recovered <= 6,
          f"{recovered} 帧")


def test_hold_and_blank(tmp: str) -> None:
    print("\n[6] 丢失保持 / 空白画面")
    w, h, f = 1280, 720, 1000.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0,
                      np.zeros(5), calibrated=True, source="selftest")
    edge_mm = 80.0
    rot = rot_x(np.pi)
    t = np.array([0.0, 0.0, 500.0])
    obj = np.array([[-edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, -edge_mm / 2, 0],
                    [-edge_mm / 2, -edge_mm / 2, 0]], np.float32)
    quad = project(intr, rot, t, obj)
    scene = np.full((h, w), 255, np.uint8)
    paint(scene, "aruco4x4_50", 0, quad)
    bgr = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
    loc = make_localizer(intr, lost_frames=5, fallback_after=8)
    first = loc.locate(bgr)
    check("先检测到", bool(first.ok))
    blank = np.full((h, w, 3), 255, np.uint8)
    states = [loc.locate(blank).state for _ in range(9)]
    check("丢失后 hold", states[0] == "hold" and states[3] == "hold", str(states))
    check("超时后 fallback", states[-1] == "fallback", str(states))
    last = loc.locate(blank)
    check("空白画面不崩且 ok=False", not last.ok)
    try:
        loc.draw(blank.copy(), last)
        check("空白画面绘制不抛异常", True)
    except Exception as exc:                          # noqa: BLE001
        check("空白画面绘制不抛异常", False, str(exc))


def test_intrinsics_file(tmp: str) -> None:
    print("\n[7] 内参文件读取与分辨率缩放")
    path = os.path.join(tmp, "camera_selftest.json")
    with open(path, "w", encoding="utf-8") as fp:
        json.dump({"imageWidth": 640, "imageHeight": 360,
                   "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 180.0,
                   "distortion": [0.0, 0.0, 0.0, 0.0, 0.0]}, fp)
    intr = Intrinsics.load(path, 1280, 720, 60.0)
    check("标定文件生效", bool(intr.calibrated))
    check("fx 按分辨率缩放", abs(intr.fx - 1000.0) < 1e-6, f"fx={intr.fx}")
    check("cx 按分辨率缩放", abs(intr.cx - 640.0) < 1e-6, f"cx={intr.cx}")
    missing = Intrinsics.load(os.path.join(tmp, "nope.json"), 1280, 720, 60.0)
    check("缺文件回退近似内参", not missing.calibrated and not missing.warning == "")
    expect = 0.5 * 1280 / np.tan(np.radians(60.0) / 2.0)
    check("近似内参 HFOV", abs(missing.fx - expect) < 1e-6,
          f"{missing.fx:.1f}")


def test_marker_png(tmp: str) -> None:
    print("\n[8] 标记 PNG 生成与回读")
    img = marker_with_quiet_zone("aruco4x4_50", 7, 600, 120)
    path = os.path.join(tmp, "marker_id7.png")
    ok, buf = cv2.imencode(".png", img)
    check("PNG 编码", bool(ok))
    if ok:
        buf.tofile(path)                     # 中文路径下也可靠
        raw = np.fromfile(path, dtype=np.uint8)
        back = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
        check("PNG 回读", back is not None and back.shape == img.shape)
        if back is not None:
            loc = make_localizer(Intrinsics(800, 800, 1000, 1000, 400, 400,
                                            np.zeros(5), calibrated=True),
                                 edge_mm=600.0 / 6.0 * 6.0, id=7)
            res = loc.locate(cv2.cvtColor(back, cv2.COLOR_GRAY2BGR))
            check("生成图能解码回 ID 7", bool(res.ok and 7 in res.ids),
                  res.reason)


def test_timing() -> None:
    print("\n[9] 检测耗时")
    w, h, f = 1920, 1080, 1663.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0,
                      np.zeros(5), calibrated=True, source="selftest")
    edge_mm = 40.0
    rot = rot_x(np.pi) @ rot_y(0.15)
    t = np.array([60.0, -35.0, 600.0])
    obj = np.array([[-edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, -edge_mm / 2, 0],
                    [-edge_mm / 2, -edge_mm / 2, 0]], np.float32)
    quad = project(intr, rot, t, obj)
    scene = np.full((h, w), 255, np.uint8)
    paint(scene, "aruco4x4_50", 0, quad)
    bgr = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
    loc = make_localizer(intr, edge_mm=edge_mm, tip_offset_mm=120.0)
    loc.locate(bgr)
    n = 10
    t0 = time.perf_counter()
    for i in range(n):
        loc.locate(bgr, frame_idx=i)
    ms = (time.perf_counter() - t0) * 1000.0 / n
    check("1080p 单帧 < 20ms", ms < 20.0, f"{ms:.1f}ms/帧")


def _save(path: str, scene, loc, res) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = np.asarray(scene).copy()
    try:
        loc.draw(out, res)
    except Exception:                                 # noqa: BLE001
        pass
    ok, buf = cv2.imencode(".png", out)
    if ok:
        buf.tofile(path)


def test_corner_smoother() -> None:
    print("\n[10] 角点短时中值 / 运动重置")
    base = np.array([[100, 100], [200, 100], [200, 200], [100, 200]],
                    np.float32)
    rng = np.random.default_rng(7)
    smoother = _CornerSmoother(True, history=7)

    def marker(corners, tracked=False):
        pts = np.asarray(corners, np.float32).reshape(4, 2)
        edges = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i]))
                 for i in range(4)]
        return DetectedMarker(
            id=0, corners=pts, edge_avg_px=float(np.mean(edges)),
            edge_min_px=float(min(edges)), edge_max_px=float(max(edges)),
            center=(float(pts[:, 0].mean()), float(pts[:, 1].mean())),
            is_tracked=tracked)

    raw_err = []
    smooth_err = []
    last = None
    for i in range(12):
        noisy = base + rng.normal(0, 0.9, (4, 2)).astype(np.float32)
        last = smoother.apply([marker(noisy)], i * 0.033)[0]
        raw_err.append(float(np.mean(np.linalg.norm(noisy - base, axis=1))))
        smooth_err.append(float(np.mean(
            np.linalg.norm(last.corners - base, axis=1))))
    check("中值降低角点噪声",
          float(np.mean(smooth_err[5:])) < float(np.mean(raw_err[5:])),
          f"raw {np.mean(raw_err[5:]):.2f}px → "
          f"smooth {np.mean(smooth_err[5:]):.2f}px")
    moved = base + np.array([25.0, 15.0], np.float32)
    out = smoother.apply([marker(moved)], 1.0)[0]
    check("大位移立即丢弃历史",
          float(np.max(np.abs(out.corners - moved))) < 1e-3)
    tracked = smoother.apply([marker(moved + 3, tracked=True)], 1.05)[0]
    check("光流跟踪帧不做中值",
          float(np.max(np.abs(tracked.corners - (moved + 3)))) < 1e-3)


def test_stabilizer() -> None:
    print("\n[11] 位姿稳定器（中值/四元数/稳定性）")
    intr = Intrinsics(1280, 720, 1000, 1000, 640, 360, np.zeros(5),
                      calibrated=True)
    stab = PoseStabilizer(intr, window=10, min_samples=5,
                          max_t_std_mm=2.0, max_r_std_deg=1.0,
                          max_joint_rms_px=3.0, required_markers=1)
    rng = np.random.default_rng(11)
    rot0 = rot_x(np.pi)
    t0 = np.array([0.0, 0.0, 500.0])
    out = None
    base_t = time.monotonic()
    for i in range(10):
        rot = rot0 @ rot_y(float(rng.normal(0, 0.002))) \
            @ rot_x(float(rng.normal(0, 0.002)))
        t = t0 + rng.normal(0, 0.3, 3)
        out = stab.add(PoseSample(
            rvec=cv2.Rodrigues(rot)[0], tvec=t, rotation=rot,
            local_bottom_mm=(0.0, 0.0, -180.0),
            joint_rms_px=0.5, used_count=1, min_edge_px=100.0,
            timestamp=base_t + i * 0.033), 20.0)
    check("有稳定输出", out is not None)
    if out is not None:
        check("10 帧后 stable=YES", out.is_stable,
              f"samples={out.samples} tStd={out.translation_std_mm:.2f}")
        check("样本数 10", out.samples == 10, str(out.samples))
        check("t 标准差 < 1mm", out.translation_std_mm < 1.0,
              f"{out.translation_std_mm:.2f}mm")
        check("稳定 t 接近真值",
              float(np.linalg.norm(np.asarray(out.tvec).ravel() - t0)) < 1.0)
        true_bottom = rot0 @ np.array([0.0, 0.0, -180.0]) + t0
        truth_px, _ = cv2.projectPoints(
            true_bottom.reshape(1, 1, 3), np.zeros(3), np.zeros(3),
            intr.matrix(), intr.dist())
        err = float(np.linalg.norm(np.asarray(out.bottom_px)
                                   - np.asarray(truth_px).reshape(2)))
        check("稳定底部投影正确", err < 2.0, f"{err:.2f}px")
    # 连续两帧 20mm 跳变 -> 清空窗口
    for k in range(1, 3):
        t = t0 + np.array([100.0 * k, 0.0, 0.0])
        rot = rot0
        stab.add(PoseSample(
            rvec=cv2.Rodrigues(rot)[0], tvec=t, rotation=rot,
            local_bottom_mm=(0.0, 0.0, -180.0),
            joint_rms_px=0.5, used_count=1, min_edge_px=100.0,
            timestamp=base_t + 0.33 + k * 0.033), 20.0)
    check("连续大跳后窗口被清空", stab.sample_count <= 2,
          str(stab.sample_count))


def test_tip_dwell() -> None:
    print("\n[11c] 尖端停留计时（识别中断保持）")
    tracker = TipDwellTracker()
    start = time.monotonic()
    tip = (0.0, 0.0, 500.0)
    last = (0.0, False, 0.0)
    for frame in range(10):
        last = tracker.update(tip, start + frame * 0.033)
    check("10 帧后进入停留", bool(last[1]), f"dwell={last[0]:.3f}s")
    after_gap = tracker.peek(start + 1.6)
    check("中断 1.2s 仍保持计时",
          bool(after_gap[1]) and after_gap[0] >= 1.2,
          f"{after_gap[0]:.3f}s")
    near = tracker.update((0.5, 0.0, 500.0), start + 1.7)
    check("回到参考点附近继续累加",
          bool(near[1]) and near[0] >= 1.3, f"{near[0]:.3f}s")
    far = tracker.update((10.0, 0.0, 500.0), start + 1.75)
    check("真移动 >3mm 后重置", not far[1] and far[0] <= 0.01,
          f"dwell={far[0]:.3f}s dev={far[2]:.1f}mm")


def test_roll_stability() -> None:
    print("\n[11d] 纯 roll：尖端稳定与停留不被打断")
    intr = Intrinsics(1280, 720, 1000, 1000, 640, 360, np.zeros(5),
                      calibrated=True)
    stab = PoseStabilizer(intr, window=10, min_samples=5,
                          max_t_std_mm=2.0, max_r_std_deg=1.0,
                          max_joint_rms_px=3.0, required_markers=2)
    rot0 = rot_x(np.pi)
    tvec = np.array([10.0, 20.0, 600.0])
    start = time.monotonic()
    last = None
    for frame in range(21):
        rotation = rot0 @ rot_z(np.deg2rad(frame * 4.0))
        last = stab.add(PoseSample(
            rvec=cv2.Rodrigues(rotation)[0], tvec=tvec.copy(),
            rotation=rotation, local_bottom_mm=(0.0, 0.0, 0.0),
            joint_rms_px=0.5, used_count=2, min_edge_px=50.0,
            timestamp=start + frame * 0.033), 10.0)
    check("纯 roll 有输出", last is not None)
    if last is not None:
        check("纯 roll 仍判稳定", bool(last.is_stable),
              f"tStd={last.translation_std_mm:.2f} "
              f"rStd={last.rotation_std_deg:.2f}")
        check("纯 roll 进入尖端停留",
              bool(last.tip_stable) and last.tip_dwell_s >= 0.3,
              f"dwell={last.tip_dwell_s:.3f}s")
        check("roll 期间不用角点窗口", not last.used_corner_window)
        check("尖端/轴倾角标准差接近 0",
              last.translation_std_mm <= 0.1
              and last.rotation_std_deg <= 0.1,
              f"{last.translation_std_mm:.3f}mm/"
              f"{last.rotation_std_deg:.3f}°")


def test_board_continuity_roll() -> None:
    print("\n[12b] Board 连续性：roll 不参与门控")
    loc = MarkerToolLocalizer({"enable": True, "role": "shadow",
                               "family": "aruco4x4_50", "id": 0,
                               "edge_mm": 40.0})
    rot0 = rot_x(np.pi)
    rvec = cv2.Rodrigues(rot0)[0].reshape(3)
    t0 = np.array([0.0, 0.0, 500.0])
    ok1 = loc._accept_board_continuity(rvec, t0, rot0, True)
    roll = rot0 @ rot_z(np.deg2rad(90.0))
    ok2 = loc._accept_board_continuity(
        cv2.Rodrigues(roll)[0].reshape(3), t0 + 0.5, roll, True)
    check("首帧与纯 roll 跳变均接受", bool(ok1 and ok2))
    tilt = rot0 @ rot_y(np.deg2rad(10.0))
    ok3 = loc._accept_board_continuity(
        cv2.Rodrigues(tilt)[0].reshape(3), t0, tilt, True)
    check("轴倾角 10° 被挂起", not ok3, loc._last_reason_extra)


def test_corner_window() -> None:
    print("\n[11b] 静止多帧角点级联合优化")
    w, h, f = 1280, 720, 1000.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0, np.zeros(5),
                      calibrated=True)
    stab = PoseStabilizer(intr, window=10, min_samples=5,
                          max_t_std_mm=2.0, max_r_std_deg=1.0,
                          max_joint_rms_px=3.0, required_markers=1)
    rot = rot_x(np.pi)
    rvec = cv2.Rodrigues(rot)[0].reshape(3)
    t0 = np.array([10.0, 20.0, 600.0])
    half = 50.0
    obj = np.array([[-half, half, 0], [half, half, 0],
                    [half, -half, 0], [-half, -half, 0]], np.float32)
    ideal = project(intr, rot, t0, obj)
    rng = np.random.default_rng(20261124)
    start = time.monotonic()
    last = None
    for frame in range(12):
        noisy_rvec = rvec + rng.normal(0, 0.002, 3)
        noisy_t = t0 + rng.normal(0, 0.2, 3)
        noisy_rot = cv2.Rodrigues(noisy_rvec)[0]
        obs = []
        for i in range(4):
            noisy = ideal[i] + rng.normal(0, 0.3, 2)
            obs.append(CornerObservation(
                0, tuple(float(v) for v in obj[i]),
                (float(noisy[0]), float(noisy[1]))))
        last = stab.add(PoseSample(
            rvec=noisy_rvec, tvec=noisy_t, rotation=noisy_rot,
            local_bottom_mm=(0.0, 0.0, -50.0),
            joint_rms_px=0.5, used_count=1, min_edge_px=50.0,
            timestamp=start + frame * 0.033,
            corner_observations=obs), 10.0)
    check("角点窗口有输出", last is not None)
    if last is not None:
        check("使用了角点窗口", bool(last.used_corner_window))
        terr = float(np.linalg.norm(np.asarray(last.tvec).ravel() - t0))
        rerr = rot_error_deg(last.rotation, rot)
        check("角点窗口 t 误差 < 1.5mm", terr < 1.5, f"{terr:.2f}mm")
        check("角点窗口 R 误差 < 0.5°", rerr < 0.5, f"{rerr:.2f}°")


def test_crown_board(tmp: str) -> None:
    print("\n[13b] 六棱台帽 Board（β=60, 19mm 侧码 + 顶码）")
    from gen_tool_board import build_crown_board
    board = build_crown_board(
        "aruco4x4_50", 65.5, 40.0, 60.0, 19.0, 23.0, 1, 0)
    check("ID 0~6 齐全", board.ids == list(range(7)), str(board.ids))
    top = board.find(0)
    side = board.find(1)
    check("顶码 r=0, z=h", top is not None
          and abs(math.hypot(top.center_mm[0], top.center_mm[1])) < 1e-6
          and abs(top.center_mm[2] - 22.0836) < 0.01,
          str(top.center_mm) if top else "missing")
    check("侧码 r=(r0+r1)/2, z=h/2", side is not None
          and abs(math.hypot(side.center_mm[0], side.center_mm[1])
                  - 26.375) < 0.01
          and abs(side.center_mm[2] - 11.0418) < 0.01,
          str(side.center_mm) if side else "missing")
    # 斜面角 60° 的物理外法线 = (sin60, 0, cos60)；法线倾角应是 30° 而非 60°
    n_side = marker_normal(side.corners_mm)
    check("60° 侧码法线 = 物理斜面外法线 (30° 倾角)",
          float(np.linalg.norm(n_side
                               - np.array([math.sin(math.radians(60.0)),
                                           0.0,
                                           math.cos(math.radians(60.0))])))
          < 1e-5, str(n_side))
    check("60° 侧码上边指向顶面",
          float(side.corners_mm[0][2]) > float(side.center_mm[2])
          if side is not None else False)
    path = board.save(os.path.join(tmp, "crown_board.json"))
    loaded = ToolBoard.load(path)
    check("保存后可重新加载", loaded.ids == list(range(7)))
    check("几何校验无 error", not loaded.warnings, str(loaded.warnings))


def test_board_tip_offset(tmp: str) -> None:
    print("\n[13c] 六棱台帽 Board + 批头尖端偏移（tip_offset_mm）")
    from gen_tool_board import build_crown_board
    w, h, f = 1920, 1080, 1663.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0,
                      np.zeros(5), calibrated=True, source="selftest")
    board = build_crown_board(
        "aruco4x4_50", 65.5, 40.0, 52.0, 14.5, 23.0, 1, 0)
    path = board.save(os.path.join(tmp, "crown_tip_offset.json"))
    tilt = np.radians(35.0)
    eye = np.array([650 * np.sin(tilt), 0.0, 650 * np.cos(tilt)])
    rot, t = look_at(eye, (0.0, 0.0, 8.0))
    bgr, _ = _board_scene(intr, board, rot, t)

    origin_px = project(intr, np.eye(3), np.zeros(3), [t])[0]
    tip_mm = 40.0
    true_tip = project(
        intr, np.eye(3), np.zeros(3),
        [t + rot @ np.array([0.0, 0.0, -tip_mm])])[0]
    check("批头尖与帽底原点在画面上明显分离",
          float(np.linalg.norm(true_tip - origin_px)) > 30.0,
          f"{float(np.linalg.norm(true_tip - origin_px)):.1f}px")
    for offset, target, label in ((0.0, origin_px, "0=原点"),
                                  (tip_mm, true_tip, "40mm=批头尖")):
        loc = make_localizer(
            intr, pose="board", board_file=path, edge_mm=0.0,
            tip_offset_mm=offset, min_edge_px=15.0, board_confirm_hits=0,
            stable_enabled=False)
        res = loc.locate(bgr)
        check(f"Board 偏移 {label} 出位姿", bool(res.ok), res.reason)
        if res.ok and res.tip_px is not None:
            err = float(np.linalg.norm(np.asarray(res.tip_px) - target))
            check(f"Board 偏移 {label} 尖端误差 < 3px", err < 3.0,
                  f"{err:.2f}px")


def test_board_partial_fallback(tmp: str) -> None:
    print("\n[13d] Board 部分检出：最少2码回退 / 跟踪框不缩水 / ROI 放大补码")
    from gen_tool_board import build_crown_board
    board = build_crown_board(
        "aruco4x4_50", 65.5, 40.0, 45.0, 12.0, 23.0, 1, 0)
    path = board.save(os.path.join(tmp, "crown_partial.json"))
    w, h, f = 1280, 720, 1000.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0,
                      np.zeros(5), calibrated=True, source="selftest")

    def mk(mid, x, y):
        pts = np.array([[x, y], [x + 40, y], [x + 40, y + 40],
                        [x, y + 40]], np.float32)
        return DetectedMarker(
            id=mid, corners=pts, edge_avg_px=40.0, edge_min_px=40.0,
            edge_max_px=40.0, center=(x + 20.0, y + 20.0))

    loc = make_localizer(
        intr, pose="board", board_file=path, edge_mm=0.0,
        tip_offset_mm=0.0, board_min_markers=2, board_confirm_hits=0)
    m1, m2 = mk(1, 100, 100), mk(2, 200, 100)
    check("Board 只检出 1 个码需要回退", loc._needs_fallback([m1]))
    check("Board 检出 2 个码不再回退", not loc._needs_fallback([m1, m2]))
    loc._track_box = (0.0, 0.0, 300.0, 300.0)
    loc._update_track([m1])
    bx = loc._track_box
    check("部分检出后跟踪框不缩水",
          bx is not None and bx[2] - bx[0] >= 300.0
          and bx[3] - bx[1] >= 300.0, str(bx))

    loc2 = make_localizer(
        intr, pose="board", board_file=path, edge_mm=0.0,
        tip_offset_mm=0.0, board_min_markers=2, board_confirm_hits=0)
    loc2._track_box = (0.0, 0.0, 300.0, 300.0)
    now = time.monotonic()
    loc2._tracks[2] = {
        "corners": m2.corners.copy(), "edge": 40.0,
        "last_seen": now, "last_detected": now, "tracked_frames": 0}
    calls = {"zoom": 0, "exclude": None}
    loc2._detect_with_fallback = (
        lambda gray, ox=0, oy=0, allow_fallback=True,
        min_edge_px=None: [m1])

    def fake_zoom(gray, now_, exclude_ids=None):
        calls["zoom"] += 1
        calls["exclude"] = set(exclude_ids or ())
        return [m2] if 2 not in calls["exclude"] else []

    loc2._detect_zoom = fake_zoom
    out = loc2._detect_near(np.zeros((h, w, 3), np.uint8))
    check("ROI 部分检出后自动放大补码",
          calls["zoom"] >= 1 and {int(m.id) for m in out} == {1, 2},
          str([m.id for m in out]))
    check("放大重试排除已检出 ID", calls["exclude"] == {1},
          str(calls["exclude"]))


def test_pose_continuity() -> None:
    print("\n[12] 位姿连续性 / 镜像分支")
    w, h, f = 1280, 720, 1000.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0, np.zeros(5),
                      calibrated=True)
    edge_mm = 80.0
    rot = rot_x(np.pi) @ rot_y(0.15)
    t = np.array([0.0, 0.0, 500.0])
    obj = np.array([[-edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, -edge_mm / 2, 0],
                    [-edge_mm / 2, -edge_mm / 2, 0]], np.float32)
    quad = project(intr, rot, t, obj)
    scene = np.full((h, w), 255, np.uint8)
    paint(scene, "aruco4x4_50", 0, quad)
    bgr = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
    loc = make_localizer(intr, stable_enabled=False, tip_filter_alpha=1.0)
    first = loc.locate(bgr, 0)
    second = loc.locate(bgr, 1)
    check("两帧都出位姿", first.ok and second.ok)
    if second.ok and second.pose is not None:
        check("第二帧使用上一帧初值",
              bool(second.pose.used_previous_guess))
        check("分支角很小", second.pose.branch_angle_deg < 5.0,
              f"{second.pose.branch_angle_deg:.2f}°")
        check("未误报方向二义", not second.pose.orientation_ambiguous)


def test_board_validator(tmp: str) -> None:
    print("\n[13] Board 校验 / 最少 2 标记 / 顶面标记")
    good = build_board(6, 20.0, 100.0, 12.0)
    issues = validate_board(good)
    check("正常 Board 无 error",
          not any(sev == "error" for sev, _m, _msg in issues),
          str([msg for sev, _m, msg in issues if sev == "error"]))
    bad = build_board(6, 20.0, 100.0, 12.0)
    m0 = bad.markers[0]
    corners = np.asarray(m0.corners_mm, np.float32).copy()
    corners[2, :] += np.array([3.0, 3.0, 0.0], np.float32)
    bad.markers[0] = ToolBoardMarker(
        id=m0.id, edge_mm=m0.edge_mm, azimuth_deg=m0.azimuth_deg,
        in_plane_deg=m0.in_plane_deg, center_mm=m0.center_mm,
        corners_mm=corners)
    issues = validate_board(bad)
    check("角点歪斜报 error",
          any(sev == "error" and mid == m0.id for sev, mid, _msg in issues))
    overlap = build_board(6, 6.0, 100.0, 12.0)
    issues = validate_board(overlap)
    check("标记重叠报 warning",
          any(sev == "warning" and "重叠" in msg for sev, _m, msg in issues))

    top = build_board(1, 0.0, 20.0, 30.0, normal_tilt_deg=90.0)
    check("顶面标记法线接近 +Z",
          is_top_facing_corners(top.markers[0].corners_mm))
    issues = validate_board(top)
    check("顶面标记跳过半径检查",
          not any(sev == "warning" and "中心半径" in msg
                  for sev, _m, msg in issues))

    path = os.path.join(tmp, "board_one.json")
    top.save(path)
    loc = make_localizer(intr=Intrinsics(1280, 720, 1000, 1000, 640, 360,
                                         np.zeros(5), calibrated=True),
                         pose="board", board_file=path, edge_mm=0.0,
                         stable_enabled=False)
    # 直接在相机空间投影一个标记，喂给 Board 求解
    rot_cam, t_cam = look_at((350.0, 0.0, 500.0), (0.0, 0.0, 20.0))
    quad = project(loc._intr, rot_cam, t_cam, top.markers[0].corners_mm)
    det = test_detected(0, quad)
    pose = loc._pose_board([det], loc._intr)
    check("单标记 Board 不出位姿", pose is None)
    check("单标记 Board 给出原因",
          "至少需要 2" in (loc._last_reason_extra or ""),
          loc._last_reason_extra)


def test_optical_flow(tmp: str) -> None:
    print("\n[14] 光流跟踪 / 黑边框校验")
    w, h, f = 1280, 720, 1000.0
    intr = Intrinsics(w, h, f, f, w / 2.0, h / 2.0, np.zeros(5),
                      calibrated=True)
    edge_mm = 80.0
    rot = rot_x(np.pi)
    t = np.array([0.0, 0.0, 500.0])
    obj = np.array([[-edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, edge_mm / 2, 0],
                    [edge_mm / 2, -edge_mm / 2, 0],
                    [-edge_mm / 2, -edge_mm / 2, 0]], np.float32)
    quad = project(intr, rot, t, obj)
    scene0 = np.full((h, w), 255, np.uint8)
    paint(scene0, "aruco4x4_50", 0, quad)
    shift = np.float32([[6, 4]])
    scene1 = np.full((h, w), 255, np.uint8)
    paint(scene1, "aruco4x4_50", 0, quad + shift)
    loc = make_localizer(intr, stable_enabled=False)
    gray0 = scene0
    gray1 = scene1
    loc._prev_gray = gray0
    now = time.monotonic()
    loc._tracks[0] = {
        "corners": quad.astype(np.float32), "edge": float(
            np.mean([np.linalg.norm(quad[(i + 1) % 4] - quad[i])
                     for i in range(4)])),
        "last_seen": now, "last_detected": now, "tracked_frames": 0}
    tracked = loc._track_flow(gray1, now)
    check("LK 跟踪到 1 个标记", len(tracked) == 1, str(len(tracked)))
    if tracked:
        err = float(np.mean(np.linalg.norm(
            tracked[0].corners - (quad + shift), axis=1)))
        check("跟踪角点误差 < 1px", err < 1.0, f"{err:.2f}px")
        check("标记为 tracked", bool(tracked[0].is_tracked))
        check("黑边框校验通过", _dark_border_ok(gray0, quad))


def test_detected(marker_id, quad):
    pts = np.asarray(quad, np.float32).reshape(4, 2)
    edges = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i]))
             for i in range(4)]
    return DetectedMarker(
        id=int(marker_id), corners=pts, edge_avg_px=float(np.mean(edges)),
        edge_min_px=float(min(edges)), edge_max_px=float(max(edges)),
        center=(float(pts[:, 0].mean()), float(pts[:, 1].mean())))


def _dark_border_ok(gray, quad) -> bool:
    from scope.marker_tool import _has_dark_border
    return bool(_has_dark_border(gray, quad))


def main() -> int:
    print(f"OpenCV {cv2.__version__}")
    print(f"输出目录 {OUT}")
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="scope_marker_selftest_")
    try:
        test_single_frontal(tmp)
        test_single_perspective(tmp)
        test_apriltag(tmp)
        test_board(tmp)
        test_roi_tracking(tmp)
        test_hold_and_blank(tmp)
        test_intrinsics_file(tmp)
        test_marker_png(tmp)
        test_timing()
        test_corner_smoother()
        test_stabilizer()
        test_corner_window()
        test_tip_dwell()
        test_roll_stability()
        test_pose_continuity()
        test_board_continuity_roll()
        test_board_validator(tmp)
        test_crown_board(tmp)
        test_board_tip_offset(tmp)
        test_board_partial_fallback(tmp)
        test_optical_flow(tmp)
    finally:
        pass
    print()
    if FAILS:
        print(f"SELFTEST: FAIL ({len(FAILS)} 项)")
        for name in FAILS:
            print(f"  - {name}")
        return 1
    print("SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

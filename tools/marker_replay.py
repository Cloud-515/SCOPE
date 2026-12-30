#!/usr/bin/env python
"""离线跑带标记的视频：输出叠加视频 + 逐帧 CSV，评估检测率与尖端稳定性。

用法:
    python tools/marker_replay.py --video out/vacuum_marker.mp4 \
        --marker config/markers/vacuum_CAM1.json \
        --out out/vacuum_marker_overlay.mp4 --csv out/vacuum_marker.csv

    # 电批六棱台帽：直接按帽版本选内置 Board（45/52/60 三种都可）
    python tools/marker_replay.py --video out/driver.mp4 --crown 52 \
        --out out/driver_overlay.mp4 --csv out/driver.csv

marker JSON 可以直接是相机配置里的 marker 块，也可以是 {"marker": {...}}。
若要临时覆盖内参：--intrinsics config/calib/camera_CAM1.json

没有真值也能看：
  - 检测率（state=ok 的帧占比）
  - 重投影 RMS 的分布（质量）
  - 相邻帧尖端跳动（稳定性，越小越好）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scope.marker_tool import (  # noqa: E402
    CROWN_PRESET_ORDER, CROWN_PRESETS, FAMILIES, DetectedMarker, Intrinsics,
    MarkerToolLocalizer, ToolBoard, ToolBoardMarker, crown_board_file,
    generate_board_marker, is_top_facing_corners)


def _detected(marker_id, quad):
    pts = np.asarray(quad, np.float32).reshape(4, 2)
    edges = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i]))
             for i in range(4)]
    return DetectedMarker(
        id=int(marker_id), corners=pts, edge_avg_px=float(np.mean(edges)),
        edge_min_px=float(min(edges)), edge_max_px=float(max(edges)),
        center=(float(pts[:, 0].mean()), float(pts[:, 1].mean())))


def _mirrored_board(board: ToolBoard) -> ToolBoard:
    """θ 取反的 Board，用于判断标定方向是否填反。"""
    markers = []
    for m in board.markers:
        if is_top_facing_corners(m.corners_mm):
            markers.append(m)
            continue
        radius = math.hypot(float(m.center_mm[0]), float(m.center_mm[1])) \
            or board.radius_mm
        data = generate_board_marker(
            m.id, m.edge_mm, radius, float(m.center_mm[2]),
            -m.azimuth_deg, m.in_plane_deg, 0.0)
        markers.append(ToolBoardMarker(
            id=m.id, edge_mm=m.edge_mm, azimuth_deg=-m.azimuth_deg,
            in_plane_deg=m.in_plane_deg,
            center_mm=tuple(data["centerToolMm"]),
            corners_mm=np.asarray(data["corners"], np.float32)))
    return ToolBoard(name=board.name + " (theta mirrored)",
                     dictionary=board.dictionary, radius_mm=board.radius_mm,
                     markers=markers)


def _board_selfcheck(loc: MarkerToolLocalizer, frames: list) -> str:
    """用保存的多标记帧比较原 Board 与 θ 取反 Board 的 joint RMS。"""
    if loc._board is None or loc._intr is None or len(frames) < 5:
        return ""
    mirrored = _mirrored_board(loc._board)
    original_rms = []
    mirrored_rms = []
    saved = loc._board
    try:
        for corners in frames:
            markers = [_detected(mid, quad) for mid, quad in corners]
            loc._board = saved
            a = loc._solve_board_robust(markers, saved, loc._intr, False)
            loc._board = mirrored
            b = loc._solve_board_robust(markers, mirrored, loc._intr, False)
            if a is not None and b is not None:
                original_rms.append(a.rms)
                mirrored_rms.append(b.rms)
    finally:
        loc._board = saved
    if len(original_rms) < 5:
        return "θ 符号检查：多标记样本不足，未判断。"
    a = statistics.median(original_rms)
    b = statistics.median(mirrored_rms)
    if b < a * 0.70:
        return (f"θ 符号检查：取反后 joint RMS 明显更低"
                f"（{b:.2f}px vs {a:.2f}px），θ 方向可能填反了。")
    if b < a * 0.95:
        return (f"θ 符号检查：取反后略低（{b:.2f}px vs {a:.2f}px），"
                "建议复核 θ 方向。")
    return f"θ 符号检查：当前方向看起来正确（{a:.2f}px，取反 {b:.2f}px）。"


def load_marker(path: str) -> dict:
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, dict) and isinstance(data.get("marker"), dict):
        data = dict(data["marker"])
    if not isinstance(data, dict):
        raise SystemExit("marker JSON 必须是对象")
    data.setdefault("enable", True)
    return data


def crown_settings(key: str, family: str | None = None) -> dict:
    """按内置六棱台帽版本生成 marker 配置（与配置台预设同一份参数）。"""
    preset = CROWN_PRESETS[str(key)]
    fam = str(family or preset["family"])
    return {
        "enable": True,
        "role": "shadow",
        "pose": "board",
        "tool": "driver",
        "family": fam,
        "board_file": crown_board_file(key, fam) or preset["board_file"],
        "intrinsics": "",
        "hfov_deg": 60.0,
        "min_edge_px": 20,
        "max_reproj_px": 2.0,
        "lost_frames": 10,
        "fallback_after": 15,
        "only_active": False,
        "apply_to": ["marker_tip"],
        "board_min_markers": 2,
        "board_confirm_hits": 2,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="标记定位离线回放")
    ap.add_argument("--video", required=True)
    ap.add_argument("--marker", default=None, help="marker 配置 JSON")
    ap.add_argument("--crown", choices=list(CROWN_PRESET_ORDER), default=None,
                    help="按内置六棱台帽版本回放（45/52/60），与 --marker 二选一")
    ap.add_argument("--family", choices=list(FAMILIES), default=None,
                    help="--crown 使用的标记家族（默认 aruco4x4_50）")
    ap.add_argument("--out", default=None, help="叠加视频（可选）")
    ap.add_argument("--csv", default=None, help="逐帧 CSV（可选）")
    ap.add_argument("--start", type=float, default=0.0, help="起始秒")
    ap.add_argument("--limit", type=float, default=None, help="处理时长（秒）")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out-scale", type=float, default=1.0)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--intrinsics", default=None)
    ap.add_argument("--hfov", type=float, default=None)
    ap.add_argument("--tip-offset-mm", type=float, default=None,
                    help="覆盖 tip_offset_mm（board 模式=帽底边到批头尖）")
    ap.add_argument("--max-rms", type=float, default=None,
                    help="覆盖 max_reproj_px（纸折帽褶皱可放宽到 5~6）")
    ap.add_argument("--conf-min", type=float, default=None,
                    help="覆盖 conf_min（纸折帽可放宽到 0.2）")
    args = ap.parse_args()

    if not args.marker and not args.crown:
        ap.error("请给 --marker <marker.json> 或 --crown {45,52,60}")
    settings = (crown_settings(args.crown, args.family) if args.crown
                else load_marker(args.marker))
    # 回放工具本身就是为了测试标记，强制打开（配置文件里的 enable=false 不影响）
    settings["enable"] = True
    if args.intrinsics:
        settings["intrinsics"] = args.intrinsics
    if args.hfov is not None:
        settings["hfov_deg"] = float(args.hfov)
    if args.tip_offset_mm is not None:
        settings["tip_offset_mm"] = float(args.tip_offset_mm)
    if args.max_rms is not None:
        settings["max_reproj_px"] = float(args.max_rms)
    if args.conf_min is not None:
        settings["conf_min"] = float(args.conf_min)
    print(json.dumps({k: settings[k] for k in sorted(settings)
                      if k in ("pose", "role", "family", "id", "edge_mm",
                               "tip_offset_mm", "board_file", "intrinsics",
                               "hfov_deg")},
                     ensure_ascii=False))

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"打不开视频 {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_idx = max(0, int(round(args.start * fps)))
    end_idx = total if not args.limit else min(
        total, start_idx + int(round(args.limit * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

    loc = MarkerToolLocalizer(settings, frame_size=(width, height))
    print(loc.info())
    if not loc.enabled:
        return 2

    writer = None
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        w = int(round(width * args.out_scale))
        h = int(round(height * args.out_scale))
        writer = cv2.VideoWriter(args.out, fourcc, fps / max(1, args.stride),
                                 (w, h))
        if not writer.isOpened():
            print(f"警告：无法写视频 {args.out}（路径可能有中文/编码不支持），"
                  "继续只统计。")
            writer = None
    rows = []
    tips = []
    rms_ok = []
    edges = []
    states = {}
    stable_n = 0
    cw_n = 0
    tip_stable_n = 0
    tip_dwells = []
    track_n = 0
    amb_n = 0
    tstds = []
    rstds = []
    pose_frames = 0
    multi_frames = []
    board_stats = {}
    if loc.pose_mode == "board" and loc._board is not None:
        for m in loc._board.markers:
            board_stats[int(m.id)] = {
                "seen": 0, "edge_sum": 0.0, "edge_n": 0,
                "res_sum": 0.0, "res_n": 0, "rejected": 0}

    for idx in range(start_idx, end_idx):
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - start_idx) % max(1, args.stride):
            continue
        t = idx / fps
        res = loc.locate(frame, idx)
        states[res.state] = states.get(res.state, 0) + 1
        if res.state in ("ok", "tracking"):
            rms_ok.append(res.rms_px)
            edges.append(res.edge_px)
            if res.tip_px is not None:
                tips.append((t, res.tip_px[0], res.tip_px[1]))
        if res.stable:
            stable_n += 1
            tstds.append(res.t_std_mm)
            rstds.append(res.r_std_deg)
        if res.corner_window:
            cw_n += 1
        if res.tip_stable:
            tip_stable_n += 1
            tip_dwells.append(float(res.tip_dwell_s))
        if res.state == "tracking":
            track_n += 1
        if res.ambiguous:
            amb_n += 1
        if board_stats and res.pose is not None:
            pose_frames += 1
            for mid in res.pose.visible_ids:
                st = board_stats.get(int(mid))
                if st is not None:
                    st["seen"] += 1
            for mid, quad in res.pose.corners:
                st = board_stats.get(int(mid))
                if st is not None:
                    pts = np.asarray(quad, np.float32)
                    st["edge_sum"] += float(np.mean(
                        [np.linalg.norm(pts[(i + 1) % 4] - pts[i])
                         for i in range(4)]))
                    st["edge_n"] += 1
            for r in res.pose.residuals:
                st = board_stats.get(int(r["id"]))
                if st is None:
                    continue
                st["res_sum"] += float(r["rms_px"])
                st["res_n"] += 1
                if not r.get("used", True):
                    st["rejected"] += 1
            if len(res.pose.visible_ids) >= 2 and len(multi_frames) < 40:
                multi_frames.append(res.pose.corners)
        rows.append({
            "t": round(t, 3), "frame": idx, "state": res.state,
            "ok": int(res.ok), "tracked": int(res.tracked),
            "stable": int(res.stable), "corner_window": int(res.corner_window),
            "tip_stable": int(res.tip_stable),
            "tip_dwell_s": round(float(res.tip_dwell_s), 3),
            "tip_dev_mm": round(float(res.tip_dev_mm), 3),
            "samples": res.samples,
            "t_std_mm": round(res.t_std_mm, 3),
            "r_std_deg": round(res.r_std_deg, 3),
            "ambiguous": int(res.ambiguous),
            "branch_deg": round(res.branch_deg, 2),
            "tip_x": round(res.tip_px[0], 2) if res.tip_px else "",
            "tip_y": round(res.tip_px[1], 2) if res.tip_px else "",
            "axis_x": round(res.axis_px[0], 4) if res.axis_px else "",
            "axis_y": round(res.axis_px[1], 4) if res.axis_px else "",
            "conf": round(res.conf, 3), "rms_px": round(res.rms_px, 3),
            "edge_px": round(res.edge_px, 1),
            "ids": ";".join(str(v) for v in res.ids),
            "lost": res.lost_frames, "reason": res.reason,
        })
        if writer is not None:
            canvas = frame.copy()
            loc.draw(canvas, res)
            if abs(args.out_scale - 1.0) > 1e-6:
                canvas = cv2.resize(canvas, (w, h),
                                    interpolation=cv2.INTER_AREA)
            writer.write(canvas)
        if args.show:
            show = frame.copy()
            loc.draw(show, res)
            cv2.imshow("marker replay", show)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    n = len(rows)
    ok_n = sum(1 for r in rows if r["ok"])
    print(f"\n帧 {n}   ok {ok_n} ({ok_n / max(1, n) * 100:.1f}%)   "
          f"状态 {states}")
    if rms_ok:
        print(f"重投影 RMS  中位 {statistics.median(rms_ok):.3f}px  "
              f"P95 {sorted(rms_ok)[int(len(rms_ok) * 0.95)]:.3f}px")
        print(f"标记边长    中位 {statistics.median(edges):.1f}px")
    if len(tips) >= 2:
        jumps = [float(np.hypot(tips[i][1] - tips[i - 1][1],
                                tips[i][2] - tips[i - 1][2]))
                 for i in range(1, len(tips))
                 if abs(tips[i][0] - tips[i - 1][0]) < 1.0]
        if jumps:
            print(f"尖端帧间跳动 中位 {statistics.median(jumps):.2f}px  "
                  f"P95 {sorted(jumps)[int(len(jumps) * 0.95)]:.2f}px")
    if tip_stable_n:
        dwells = np.asarray(tip_dwells, np.float64)
        print(f"尖端停留      tipStable {tip_stable_n}/{n}"
              f"  dwell max {float(dwells.max()):.1f}s"
              f"  median {float(np.median(dwells)):.1f}s")
    if stable_n:
        print(f"稳定输出      stable {stable_n}/{n}"
              f"（{stable_n / max(1, n) * 100:.0f}%）  "
              f"tStd 中位 {statistics.median(tstds):.2f}mm  "
              f"Rstd 中位 {statistics.median(rstds):.2f}°")
    if cw_n:
        print(f"角点窗口      {cw_n}/{n}（静止多帧联合优化）")
    if track_n or amb_n:
        print(f"TRACKING 帧 {track_n}  方向二义帧 {amb_n}")
    if board_stats:
        print(f"\nBoard 自检：有效位姿 {pose_frames}/{n} "
              f"({pose_frames / max(1, n) * 100:.0f}%)")
        print(" ID  z(mm)  可见帧  可见%  平均边长  平均残差  剔除  状态")
        for m in sorted(loc._board.markers, key=lambda x: int(x.id)):
            st = board_stats[int(m.id)]
            pct = st["seen"] * 100.0 / max(1, n)
            avg_edge = st["edge_sum"] / max(1, st["edge_n"])
            avg_res = st["res_sum"] / max(1, st["res_n"])
            if st["seen"] == 0:
                status = "未检测到"
            elif avg_res > 5:
                status = "残差偏大"
            elif st["rejected"] > 0.1 * max(1, st["seen"]):
                status = "经常被剔除"
            elif pct < 20:
                status = "可见率低"
            else:
                status = "OK"
            print(f"{int(m.id):3d} {float(m.center_mm[2]):6.1f} "
                  f"{st['seen']:6d} {pct:6.1f}% {avg_edge:8.0f} "
                  f"{avg_res:8.2f} {st['rejected']:4d}  {status}")
        hint = _board_selfcheck(loc, multi_frames)
        if hint:
            print(hint)
    if rows:
        lost = [r for r in rows if not r["ok"]]
        if lost:
            from collections import Counter
            reasons = Counter((r["reason"] or "")[:60] for r in lost)
            print("丢失原因 top:")
            for reason, count in reasons.most_common(3):
                print(f"  {count:5d}  {reason}")

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
            writer_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys())
                                        if rows else ["t"])
            writer_csv.writeheader()
            writer_csv.writerows(rows)
        print(f"CSV 已写入 {args.csv}")
    if args.out:
        print(f"叠加视频已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

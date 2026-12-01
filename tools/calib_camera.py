#!/usr/bin/env python
"""棋盘格相机标定 → camera.json（与 C# 版同格式，两边都能读）。

相机内参决定“毫米级 t”是否可信；不做标定用 HFOV 近似也能出尖端（约 2~4px
误差），但要做精密测量/畸变较大的镜头，建议标一次。

用法:
    # 实时相机：空格抓一张（必须找到棋盘格），回车结束并标定
    python tools/calib_camera.py --camera 0 --pattern 9x6 --square-mm 25 \
        --out config/calib/camera_CAM1.json

    # 离线：从视频里自动采样
    python tools/calib_camera.py --video calib_board.mp4 --pattern 9x6 \
        --square-mm 25 --count 20 --out config/calib/camera_CAM1.json

    # 离线：从图片目录
    python tools/calib_camera.py --images out/calib_frames --pattern 9x6 \
        --square-mm 25 --out config/calib/camera_CAM1.json

pattern 是“内角点”数量：列×行，不是方格数。9x6 = 横向 9 个内角点、纵向 6 个。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scope.pipeline import _apply_capture_settings, _open_capture  # noqa: E402

FLAGS = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)


def find_corners(gray, pattern, subpix=True):
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags=FLAGS)
    if not ok:
        return None
    if subpix:
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
    return corners.reshape(-1, 2)


def object_points(pattern, square_mm):
    cols, rows = pattern
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)
    return obj


def calibrate(views, pattern, square_mm, size):
    obj = object_points(pattern, square_mm)
    objpoints = [obj.copy() for _ in views]
    imgpoints = [v.reshape(-1, 1, 2) for v in views]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, size, None, None)
    return float(rms), K, np.asarray(dist).reshape(-1), rvecs, tvecs


def write_camera_json(path, size, K, dist, rms):
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    data = {
        "imageWidth": int(size[0]),
        "imageHeight": int(size[1]),
        "fx": round(float(K[0, 0]), 6),
        "fy": round(float(K[1, 1]), 6),
        "cx": round(float(K[0, 2]), 6),
        "cy": round(float(K[1, 2]), 6),
        "distortion": [round(float(v), 8) for v in dist],
        "rmsPx": round(float(rms), 4),
        "note": "SCOPE tools/calib_camera.py 生成；与 ArUcoAprilTag camera.json 兼容",
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def collect_from_source(args, pattern):
    """从视频/图片目录采集棋盘格角点。返回 (views, size)。"""
    views = []
    size = None
    sources = []
    if args.video:
        sources = [("video", args.video)]
    elif args.images:
        files = []
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
            files.extend(glob.glob(os.path.join(args.images, ext)))
        sources = [("image", p) for p in sorted(files)]
    else:
        raise SystemExit("需要 --camera / --video / --images 之一")

    if sources and sources[0][0] == "video":
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit(f"打不开视频 {args.video}")
        idx = 0
        last_take = -999
        while len(views) < args.count:
            ok, frame = cap.read()
            if not ok:
                break
            if size is None:
                size = (int(frame.shape[1]), int(frame.shape[0]))
            if idx % max(1, args.frame_stride) == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                corners = find_corners(gray, pattern)
                if corners is not None and idx - last_take >= args.min_gap:
                    views.append(corners)
                    last_take = idx
                    print(f"  采集 {len(views)}/{args.count}（帧 {idx}）")
            idx += 1
        cap.release()
        return views, size

    for kind, path in sources:
        img = None
        try:
            buf = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
        except (OSError, ValueError):
            img = None
        if img is None:
            continue
        if size is None:
            size = (int(img.shape[1]), int(img.shape[0]))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = find_corners(gray, pattern)
        if corners is not None:
            views.append(corners)
            print(f"  采集 {len(views)}/{args.count}（{os.path.basename(path)}）")
        if len(views) >= args.count:
            break
    return views, size


def collect_live(args, pattern):
    """实时相机：空格抓拍，回车结束，Esc 取消。返回 (views, size)。"""
    settings = {
        "width": args.width, "height": args.height, "fps": args.fps,
        "backend": args.backend, "fourcc": args.fourcc,
        "buffer_size": 1, "lock_exposure": False, "exposure": -6.0,
        "lock_white_balance": True,
    }
    cap = _open_capture(args.camera, settings)
    status = _apply_capture_settings(cap, settings)
    print(f"相机 {args.camera}: {status.get('actual')}")
    views = []
    size = None
    print("空格=抓拍（必须检测到棋盘格）；回车=结束；Esc=取消")
    print("提示：拍 15~25 张不同角度/位置的棋盘格，覆盖画面四角。")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("相机读帧失败")
            break
        if size is None:
            size = (int(frame.shape[1]), int(frame.shape[0]))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners = find_corners(gray, pattern)
        vis = frame.copy()
        if corners is not None:
            cv2.drawChessboardCorners(vis, pattern, corners.reshape(-1, 1, 2),
                                      True)
            cv2.putText(vis, f"FOUND  captured {len(views)}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 255, 0), 2, cv2.LINE_AA)
        else:
            cv2.putText(vis, f"searching...  captured {len(views)}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow("SCOPE camera calibration", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            views = []
            break
        if key in (10, 13):
            break
        if key == 32 and corners is not None:
            views.append(corners)
            print(f"  抓拍 {len(views)}（至少 8 张才能标定）")
    cap.release()
    cv2.destroyAllWindows()
    return views, size


def main() -> int:
    ap = argparse.ArgumentParser(description="棋盘格相机标定 → camera.json")
    ap.add_argument("--camera", type=int, default=None, help="实时相机索引")
    ap.add_argument("--video", default=None, help="离线视频")
    ap.add_argument("--images", default=None, help="离线图片目录")
    ap.add_argument("--pattern", default="9x6", help="内角点 列x行")
    ap.add_argument("--square-mm", type=float, default=25.0,
                    help="棋盘格方格边长（mm）")
    ap.add_argument("--count", type=int, default=20, help="最多采集帧数")
    ap.add_argument("--frame-stride", type=int, default=5)
    ap.add_argument("--min-gap", type=int, default=10,
                    help="视频模式两次采集的最小帧间隔")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--backend", default="dshow", choices=["auto", "dshow", "msmf"])
    ap.add_argument("--fourcc", default="MJPG")
    ap.add_argument("--min-views", type=int, default=8)
    ap.add_argument("--out", default="config/calib/camera_CAM1.json")
    args = ap.parse_args()

    try:
        cols, rows = [int(v) for v in str(args.pattern).lower().split("x")]
    except ValueError:
        raise SystemExit("--pattern 格式应为 9x6（内角点 列x行）")
    pattern = (cols, rows)

    if args.camera is not None:
        views, size = collect_live(args, pattern)
    else:
        views, size = collect_from_source(args, pattern)
    print(f"共采集 {len(views)} 张有效棋盘格")
    if len(views) < args.min_views:
        print(f"有效帧不足（至少 {args.min_views} 张），无法可靠标定。")
        print("建议：打印 A4 棋盘格，覆盖画面四角/中心、不同倾斜角度各拍几张。")
        return 2
    if size is None:
        raise SystemExit("无法确定图像尺寸")
    rms, K, dist, rvecs, tvecs = calibrate(views, pattern, args.square_mm, size)
    path = write_camera_json(args.out, size, K, dist, rms)
    print(f"标定完成：重投影 RMS {rms:.3f}px → {path}")
    print(f"  fx={K[0, 0]:.2f} fy={K[1, 1]:.2f} cx={K[0, 2]:.2f} cy={K[1, 2]:.2f}")
    print(f"  畸变 {np.round(dist, 4).tolist()}")
    if rms > 1.0:
        print("警告：RMS > 1.0px，检查棋盘格是否平整、角点是否清晰、是否混入不同分辨率。")
    else:
        print("质量良好。把该文件填进工位相机配置的 intrinsics。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

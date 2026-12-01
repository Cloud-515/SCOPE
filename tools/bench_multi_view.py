"""多 USB/RTSP 相机性能基准：只读配置，不写盘。

用法::
    python tools/bench_multi_view.py --devices 0,1 --width 1280 --height 720 --fps 15 --seconds 20
    python tools/bench_multi_view.py --rtsp rtsp://... --rtsp rtsp://...

输出每路实际 FPS、track/detect 平均耗时、总帧数。用于现场判断
USB 带宽/CPU 是否够，不做任何判定或录像。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scope.config import CameraConfig, ConfigStore
from SCOPE_App.app.services.engine import EnginePipeline


def build_station(store, devices, rtsps, args):
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration(station.calibration_id)
    cams = []
    n = 1
    for idx in devices:
        cams.append(CameraConfig(
            id=f"CAM{n}", name=f"USB#{idx}", role="primary" if n == 1 else "detail",
            source="device", device_index=int(idx), width=args.width,
            height=args.height, fps=args.fps, backend=args.backend,
            fourcc=args.fourcc, buffer_size=1))
        n += 1
    for url in rtsps:
        cams.append(CameraConfig(
            id=f"CAM{n}", name=f"RTSP#{n}", role="primary" if n == 1 else "detail",
            source="rtsp", rtsp=url, width=args.width, height=args.height,
            fps=args.fps, backend=args.backend, fourcc=args.fourcc,
            buffer_size=1))
        n += 1
    station.cameras = cams
    station.sync_primary_camera()
    for cam in cams:
        if calib.view(cam.id) is None:
            calib.add_view(cam.id, cam.name, copy_from=calib.view_ids()[0])
    # 基准让每路都跑全部工步，测最坏情况的检测负载。
    all_ids = [c.id for c in cams]
    for st in recipe.steps:
        st.views = list(all_ids)
        st.fusion = "any"
    return station, recipe, calib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", default="")
    ap.add_argument("--rtsp", action="append", default=[])
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--backend", default="dshow")
    ap.add_argument("--fourcc", default="MJPG")
    ap.add_argument("--seconds", type=float, default=20.0)
    args = ap.parse_args()
    devices = [int(x) for x in args.devices.split(",") if x.strip()]
    if not devices and not args.rtsp:
        print("need --devices 0,1 or --rtsp ...")
        return 1
    store = ConfigStore(ROOT / "config")
    station, recipe, calib = build_station(store, devices, args.rtsp, args)
    try:
        pipe = EnginePipeline(station, recipe, calib)
    except BaseException as exc:
        print("open failed:", exc)
        return 2
    print("views", [(v.id, v.name, v.source_desc) for v in pipe.views.values()])
    counts = {vid: 0 for vid in pipe.views}
    tt = {vid: 0.0 for vid in pipe.views}
    td = {vid: 0.0 for vid in pipe.views}
    seq = pipe.pipe.seq
    all_steps = {p.id for p in (seq.plan if seq is not None else [])}
    t0 = time.perf_counter()
    try:
        while time.perf_counter() - t0 < args.seconds:
            active = set(all_steps)
            for vid in pipe.views:
                t1 = time.perf_counter()
                ok, frame = pipe.read(vid)
                if not ok:
                    continue
                pipe.track(frame, vid)
                t2 = time.perf_counter()
                pipe.set_active_steps(vid, active)
                pipe.detect_view(vid, frame, time.perf_counter() - t0,
                                 active_steps=active)
                t3 = time.perf_counter()
                counts[vid] += 1
                tt[vid] += (t2 - t1) * 1000.0
                td[vid] += (t3 - t2) * 1000.0
    finally:
        elapsed = max(1e-6, time.perf_counter() - t0)
        for vid, n in counts.items():
            print(f"{vid}: {n / elapsed:5.1f} FPS  "
                  f"read+track {tt[vid] / max(1, n):6.1f}ms  "
                  f"detect {td[vid] / max(1, n):6.1f}ms  frames={n}")
        for v in pipe.views.values():
            try:
                v.pipe.cap.release()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""粗略量化黑白模式比彩色慢在哪：HandTarget / EdgeSticker / 整条 process。"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.config import ConfigStore, compile_plan  # noqa: E402
from scope.detector_blocks import DetectContext  # noqa: E402
from scope.detectors import EdgeStickerDetector  # noqa: E402
from scope.pipeline import PipelineConfig, ScopePipeline  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.targets import HandTarget  # noqa: E402

VIDEO = "参考视频.mp4"


def frames(start_s: float, n: int):
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * fps))
    out = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out, fps


def bench_hand(fs, fps):
    color = HandTarget({"mono": 0, "half_res": 1})
    mono = HandTarget({"mono": 1, "half_res": 1})
    try:
        roi = RoiConfig.load("config/roi.json")
        mono.set_work_area(roi.board_quad)
    except Exception:
        pass
    tc = tm = 0.0
    for i, f in enumerate(fs):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        mb = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        mhsv = cv2.cvtColor(mb, cv2.COLOR_BGR2HSV)
        t0 = time.perf_counter()
        color.update(f, hsv, g, i / fps)
        tc += time.perf_counter() - t0
        t0 = time.perf_counter()
        mono.update(mb, mhsv, g, i / fps)
        tm += time.perf_counter() - t0
    n = max(1, len(fs))
    print(f"HandTarget   color {tc/n*1000:7.2f} ms/frame   mono {tm/n*1000:7.2f} ms/frame")


def bench_sticker(fs, roi):
    # 用恒等变换取矫正图（只看算子成本，不追求识别正确）
    rects = []
    for f in fs:
        try:
            rects.append(roi.to_rectified(f, np.eye(3, dtype=np.float32)))
        except Exception:
            pass
    for mono in (False, True):
        det = EdgeStickerDetector(roi, mono=mono)
        t0 = time.perf_counter()
        for r in rects:
            hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV)
            g = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
            det.update(r, hsv=hsv, gray=g, active=True)
        dt = time.perf_counter() - t0
        print(f"EdgeSticker  {'mono' if mono else 'color':5s} {dt/max(1,len(rects))*1000:7.2f} ms/frame")


def bench_pipeline(mono: bool, frames_n: int):
    store = ConfigStore("config")
    st = store.load_station("ST01")
    rp = store.load_recipe("RP01")
    calib = store.load_calibration(st.calibration_id)
    cfg = PipelineConfig(
        video=VIDEO, source=VIDEO,
        roi_data=calib.to_roi_dict(), detector_params=rp.detector_params(),
        step_plan=compile_plan(rp), ref_time=calib.reference_time,
        warmup_frames=int(rp.runtime.warmup_frames), stride=1, mono=mono,
    )
    pipe = ScopePipeline(cfg)
    pipe.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    n = 0
    t0 = time.perf_counter()
    for i in range(frames_n):
        ok, f = pipe.cap.read()
        if not ok:
            break
        pipe.tracker.update(f)
        pipe.process(f, pipe.tracker.frame_to_ref_matrix(), i / pipe.fps)
        n += 1
    dt = time.perf_counter() - t0
    print(f"process      {'mono' if mono else 'color':5s} {dt/max(1,n)*1000:7.2f} ms/frame  ({n} frames)")
    pipe.cap.release()


def main():
    fs, fps = frames(20.0, 90)
    print(f"{len(fs)} frames @ {fps:.1f}fps")
    bench_hand(fs, fps)
    roi = RoiConfig.load("config/roi.json")
    bench_sticker(fs, roi)
    bench_pipeline(False, 90)
    bench_pipeline(True, 90)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""对比 off vs head_gate：假音频门控（70s 起开），看环覆盖/完成时刻。"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.detectors import DustCoverageDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402


class FakeGate:
    def __init__(self, on_at: float = 70.0):
        self.on_at = float(on_at)

    def is_on(self, t: float) -> bool:
        return float(t) >= self.on_at

    def info(self):
        return f"fake audio on_at={self.on_at}"


def main() -> None:
    src = os.path.join(ROOT, "参考视频.mp4")
    cap = cv2.VideoCapture(src)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    roi = RoiConfig.load(os.path.join(ROOT, "config", "roi.json"))
    dets = {
        "off": DustCoverageDetector(roi, tool_mode="off"),
        "head_gate": DustCoverageDetector(roi, tool_mode="head_gate",
                                          head_stride=1,
                                          head_conf_min=0.85),
    }
    for d in dets.values():
        d.set_audio_gate(FakeGate(70.0))
        d.reset_counts()
    i0, i1 = int(66 * fps), min(n - 1, int(82 * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    t0 = time.perf_counter()
    frames = 0
    next_print = 67.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx = i0 + frames
        if idx > i1:
            break
        t = idx / fps
        rect = roi.to_rectified(frame, np.eye(3, dtype=np.float32))
        rect_hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        rect_gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        ref = cv2.resize(frame, None, fx=0.5, fy=0.5,
                         interpolation=cv2.INTER_AREA)
        ref_hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        for name, d in dets.items():
            d.update(rect, t=t, gray=rect_gray, hsv=rect_hsv, active=True,
                     ref_bgr=ref, ref_hsv=ref_hsv, ref_gray=ref_gray,
                     ref_scale=0.5)
        frames += 1
        if t >= next_print:
            line = [f"t={t:5.1f}"]
            for name, d in dets.items():
                line.append(
                    f"{name}: cov={d.coverage:.3f} passed={d.passed_count}"
                    f" ok={int(d.last_count_ok)} head={int(d.last_head_present)}"
                    f" stage={d.head_stage or '-'} conf={d.head_conf:.2f}")
            print("  ".join(line))
            next_print += 1.0
    cap.release()
    el = time.perf_counter() - t0
    print(f"\nframes={frames} elapsed={el:.2f}s "
          f"avg={el / max(1, frames) * 1000:.1f}ms/frame")
    for name, d in dets.items():
        print(f"{name}: coverage={d.coverage:.4f} passed={d.passed_count} "
              f"done={d.done} head_stage={d.head_stage or '-'}")


if __name__ == "__main__":
    main()


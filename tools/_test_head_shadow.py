#!/usr/bin/env python
"""测试 DustCoverageDetector 的 head_shadow 模式（不改吸尘判据）。"""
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


def imwrite_u(path: str, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".jpg", img,
                           [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if ok:
        buf.tofile(path)


def main() -> None:
    src = os.path.join(ROOT, "参考视频.mp4")
    cap = cv2.VideoCapture(src)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    roi = RoiConfig.load(os.path.join(ROOT, "config", "roi.json"))
    det = DustCoverageDetector(roi, tool_mode="head_shadow", head_stride=2)
    det.reset_counts()
    i0, i1 = int(70 * fps), min(n - 1, int(82 * fps))
    out_dir = os.path.join(ROOT, "out", "head_shadow")
    os.makedirs(out_dir, exist_ok=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    t0 = time.perf_counter()
    frames = 0
    last_print = -1.0
    for idx in range(i0, i1 + 1):
        ok, frame = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rect = roi.to_rectified(frame, np.eye(3, dtype=np.float32))
        rect_hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        rect_gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        ref = cv2.resize(frame, None, fx=0.5, fy=0.5,
                         interpolation=cv2.INTER_AREA)
        ref_hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        t = idx / fps
        det.update(rect, t=t, gray=rect_gray, hsv=rect_hsv, active=True,
                   ref_bgr=ref, ref_hsv=ref_hsv, ref_gray=ref_gray,
                   ref_scale=0.5)
        frames += 1
        res = det.head_result
        if t - last_print >= 0.5:
            last_print = t
            best = res.best if res is not None else None
            print(f"t={t:6.2f} locked={int(bool(res and res.locked))} "
                  f"stage={getattr(best, 'stage', '-')} "
                  f"tip={getattr(res, 'tip', None)} "
                  f"conf={getattr(res, 'conf', 0.0):.2f} "
                  f"rect={det.head_tip_rect} cov={det.coverage:.3f}")
        if idx % 15 == 0 and det.head_tip_rect is not None:
            p = cv2.perspectiveTransform(
                np.float32([[[det.head_tip_rect[0], det.head_tip_rect[1]]]]),
                roi.H_board_inv).reshape(-1, 2)[0]
            vis = frame.copy()
            cv2.drawMarker(vis, (int(p[0]), int(p[1])), (0, 255, 0),
                           cv2.MARKER_CROSS, 26, 2)
            cv2.putText(vis, f"HEAD {det.head_stage} {det.head_conf:.2f}",
                        (int(p[0]) + 10, max(20, int(p[1]) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                        cv2.LINE_AA)
            imwrite_u(os.path.join(out_dir, f"frame_{idx:06d}.jpg"), vis)
    el = time.perf_counter() - t0
    cap.release()
    print(f"frames={frames} elapsed={el:.2f}s "
          f"avg={el / max(1, frames) * 1000:.2f}ms/frame "
          f"fps={frames / max(1e-6, el):.1f}")
    print(f"标注帧: {out_dir}")


if __name__ == "__main__":
    main()

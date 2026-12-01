#!/usr/bin/env python
"""连续帧测试吸尘头锁定（开发用）。"""
from __future__ import annotations

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.vacuum_head import VacuumHeadDetector  # noqa: E402


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "参考视频.mp4")
    start = float(sys.argv[2]) if len(sys.argv) > 2 else 66.0
    end = float(sys.argv[3]) if len(sys.argv) > 3 else 82.0
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    cap = cv2.VideoCapture(src)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    i0 = max(0, int(start * fps))
    i1 = min(n - 1, int(end * fps))
    det = VacuumHeadDetector()
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    last = None
    for idx in range(i0, i1 + 1, max(1, step)):
        ok, frame = cap.read()
        if not ok:
            break
        # 按 step 跳帧时，读指针已经前进 step 帧
        if step > 1:
            for _ in range(step - 1):
                cap.grab()
        t = idx / fps
        res = det.detect(frame, t=t, frame_idx=idx)
        state = (res.locked, res.best.stage if res.best else None,
                 res.best.reject_reason if res.best else None)
        if state != last or idx % int(round(fps)) == 0:
            b = res.best
            print(f"t={t:6.2f} locked={int(res.locked)} tip={res.tip} "
                  f"conf={res.conf:.2f} cands={len(res.candidates)} "
                  f"best={None if b is None else (b.stage, round(b.score, 2), b.reject_reason)} "
                  f"info={res.last_info}")
            last = state
    cap.release()


if __name__ == "__main__":
    main()

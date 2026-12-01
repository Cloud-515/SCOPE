#!/usr/bin/env python
"""快速检查吸尘头候选（开发用）。"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.vacuum_head import VacuumHeadDetector  # noqa: E402


def imwrite_u(path: str, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".jpg", img,
                           [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if ok:
        buf.tofile(path)


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else "参考视频.mp4"
    times = [float(v) for v in (sys.argv[2].split(",")
                                if len(sys.argv) > 2 else
                                ["68", "70", "72", "74", "76", "78", "80"])]
    cap = cv2.VideoCapture(src)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    det = VacuumHeadDetector()
    prev_gray = None
    out_dir = os.path.join(ROOT, "out", "vac_head_probe")
    os.makedirs(out_dir, exist_ok=True)
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok:
            print(f"t={t} 读取失败")
            continue
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cands = det.candidates(frame, hsv, gray, t=t,
                               frame_idx=int(t * fps),
                               include_rejects=True,
                               prev_gray=prev_gray,
                               require_motion=False)
        prev_gray = gray
        print(f"t={t} 候选 {len(cands)}")
        vis = frame.copy()
        for i, c in enumerate(cands):
            x, y, w, h = [int(v) for v in c.bbox]
            col = (0, 220, 0) if c.stage == "head" else (0, 160, 255)
            cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
            if c.tip:
                tx, ty = int(c.tip[0]), int(c.tip[1])
                cv2.circle(vis, (tx, ty), 6, (0, 0, 255), 2)
                cv2.line(vis, (tx, ty), (tx, ty - 40), (0, 0, 255), 2)
            cv2.putText(vis, f"#{i + 1} {c.stage} {c.score:.2f}",
                        (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, col, 2, cv2.LINE_AA)
            print(f"  #{i + 1} stage={c.stage} source={c.source} "
                  f"score={c.score:.2f} tip={c.tip} "
                  f"band={c.band_bbox} tube={c.tube_bbox} "
                  f"head={c.head_bbox} reason={c.reject_reason} "
                  f"feat={c.features}")
        imwrite_u(os.path.join(out_dir, f"ann_{t:05.1f}.jpg"), vis)
    cap.release()
    print(f"标注图目录: {out_dir}")


if __name__ == "__main__":
    main()

"""带跟踪的四角大图（紧裁剪）：只跑跟踪，不做检测。"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.config.store import ConfigStore
from SCOPE_App.app.services.engine import EnginePipeline

OUT = "out/screw_diag/tight"
TIMES = [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else
                            "8,9,10,11,12,13,14,15,16,18,20".split(","))]
EXPAND = float(sys.argv[2]) if len(sys.argv) > 2 else 1.35
S = 72
SCALE = 6


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    store = ConfigStore("config")
    eng = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                         store.load_calibration("CL01"))
    pipe = eng.pipe
    fps = pipe.fps
    eng.seek(0)
    targets = [int(round(t * fps)) for t in TIMES]
    ti = 0
    idx = 0
    while ti < len(targets):
        ok, frame = eng.read()
        if not ok:
            break
        eng.track(frame)
        if idx >= targets[ti]:
            r2f = pipe.tracker.ref_to_frame_matrix()
            tiles = []
            for c in pipe.roi.corners:
                q = np.asarray(c.quad, np.float32).reshape(-1, 2)
                center = q.mean(axis=0)
                q = center + (q - center) * EXPAND
                src = cv2.perspectiveTransform(q.reshape(-1, 1, 2),
                                               r2f.astype(np.float64)).reshape(-1, 2)
                M = cv2.getPerspectiveTransform(src.astype(np.float32),
                                                np.float32([[0, 0], [S, 0], [S, S], [0, S]]))
                p = cv2.warpPerspective(frame, M, (S, S), flags=cv2.INTER_CUBIC,
                                        borderMode=cv2.BORDER_REPLICATE)
                p = cv2.resize(p, (S * SCALE, S * SCALE), interpolation=cv2.INTER_NEAREST)
                cv2.putText(p, c.name[:2], (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2, cv2.LINE_AA)
                tiles.append(p)
            img = np.hstack(tiles)
            cv2.putText(img, f"t={TIMES[ti]:.0f}s", (10, S * SCALE - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
            name = os.path.join(OUT, f"t{TIMES[ti]:05.1f}.png")
            ok2, buf = cv2.imencode(".png", img)
            if ok2:
                buf.tofile(name)
                print("saved", name)
            ti += 1
        idx += 1


if __name__ == "__main__":
    main()

"""提取每个角在 0~T 秒的跟踪小块序列（npz + 接触样张），用于离线算法实验。"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.config.store import ConfigStore
from SCOPE_App.app.services.engine import EnginePipeline

OUT = "out/screw_diag/seq"
T_SEC = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
EXPAND = float(sys.argv[2]) if len(sys.argv) > 2 else 1.2
STRIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 1
S = 80
os.makedirs(OUT, exist_ok=True)


def main() -> None:
    store = ConfigStore("config")
    eng = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                         store.load_calibration("CL01"))
    pipe = eng.pipe
    fps = pipe.fps
    total = int(T_SEC * fps)
    samples = {i: [] for i in range(len(pipe.roi.corners))}
    times = []
    eng.seek(0)
    idx = 0
    while idx < total:
        ok, frame = eng.read()
        if not ok:
            break
        eng.track(frame)
        if idx % STRIDE == 0:
            r2f = pipe.tracker.ref_to_frame_matrix()
            for i, c in enumerate(pipe.roi.corners):
                q = np.asarray(c.quad, np.float32).reshape(-1, 2)
                center = q.mean(axis=0)
                q = center + (q - center) * EXPAND
                src = cv2.perspectiveTransform(q.reshape(-1, 1, 2),
                                               r2f.astype(np.float64)).reshape(-1, 2)
                M = cv2.getPerspectiveTransform(src.astype(np.float32),
                                                np.float32([[0, 0], [S, 0], [S, S], [0, S]]))
                p = cv2.warpPerspective(frame, M, (S, S), flags=cv2.INTER_AREA,
                                        borderMode=cv2.BORDER_REPLICATE)
                samples[i].append(p)
            times.append(idx / fps)
        idx += 1
    arrs = {f"c{i}": np.stack(v) for i, v in samples.items()}
    np.savez_compressed(os.path.join(OUT, f"patches_e{EXPAND}_s{STRIDE}.npz"),
                        times=np.asarray(times), **arrs)
    print("saved npz, frames", len(times), "patches", arrs["c0"].shape)

    # 接触样张：每 0.5s 一列
    step = max(1, int(round(0.5 * fps / STRIDE)))
    for i in range(len(samples)):
        cols = []
        for k in range(0, len(samples[i]), step):
            p = samples[i][k]
            p = cv2.resize(p, (S * 2, S * 2), interpolation=cv2.INTER_NEAREST)
            cv2.putText(p, f"{times[k]:.1f}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 255, 255), 1, cv2.LINE_AA)
            cols.append(p)
        if not cols:
            continue
        while len(cols) % 6:
            cols.append(np.zeros_like(cols[0]))
        rows = [np.hstack(cols[j:j + 6]) for j in range(0, len(cols), 6)]
        sheet = np.vstack(rows)
        name = os.path.join(OUT, f"sheet_c{i}.png")
        ok2, buf = cv2.imencode(".png", sheet)
        if ok2:
            buf.tofile(name)
        print("sheet ->", name, sheet.shape)


if __name__ == "__main__":
    main()

"""诊断：按主程序路径跑完整视频，输出四角螺丝检测的逐帧指标与角块拼图。

用法:
    python tools/_diag_corner_screw.py [--limit 秒] [--stride 帧]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.config.store import ConfigStore
from SCOPE_App.app.services.engine import EnginePipeline

OUT = "out/screw_diag"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--montage-every", type=int, default=15)
    ap.add_argument("--tag", default="before")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    store = ConfigStore("config")
    eng = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                         store.load_calibration("CL01"))
    pipe = eng.pipe
    print("video:", pipe.cfg.source, "fps:", pipe.fps, "total:", pipe.total,
          "ref:", pipe.ref_frame_index, "scale:", pipe.tracker.scale)
    print("corner params:", {k: v for k, v in vars(pipe.corners).items()
                             if isinstance(v, (int, float, str))})

    names = [c.name for c in pipe.roi.corners]
    rows = []
    idx = eng.start_index()
    eng.seek(idx)
    n = 0
    t0 = time.perf_counter()
    montage = []
    montage_t = 0.0
    last_t = -1.0
    limit_frames = None if args.limit is None else int(args.limit * pipe.fps)

    while True:
        ok, frame = eng.read()
        if not ok:
            break
        if limit_frames is not None and n >= limit_frames:
            break
        if n % args.stride:
            idx += 1
            n += 1
            continue
        t = idx / pipe.fps
        eng.track(frame)
        det = eng.detect(frame, t)

        # 复刻 update_frame 的取块方式，保存当前四个角块
        S = pipe.corners.patch_size
        r2f = pipe.tracker.ref_to_frame_matrix()
        tiles = []
        for c in pipe.roi.corners:
            q = np.asarray(c.quad, dtype=np.float32).reshape(-1, 2)
            center = q.mean(axis=0)
            q = center + (q - center) * pipe.corners.search_expand
            src = cv2.perspectiveTransform(q.reshape(-1, 1, 2),
                                           r2f.astype(np.float64)).reshape(-1, 2)
            M = cv2.getPerspectiveTransform(src.astype(np.float32),
                                            np.float32([[0, 0], [S, 0], [S, S], [0, S]]))
            p = cv2.warpPerspective(frame, M, (S, S), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
            tiles.append(cv2.resize(p, (128, 128), interpolation=cv2.INTER_NEAREST))

        cst = det["corners"]
        state = det["state"]
        row = [round(t, 3)]
        for c in cst:
            row += [round(c.light_ratio, 4), round(c.contrast, 4), round(c.motion, 4),
                    c.stable_frames, int(c.present), int(c.changed), int(c.removed),
                    int(c.installed), int(c.done)]
        row += [round(state.steps[k].progress, 3) if state.steps.get(k) else 0.0
                for k in state.steps]
        rows.append(row)

        if n - montage_t >= args.montage_every * pipe.fps / 30.0:
            img = np.hstack(tiles)
            for i, c in enumerate(cst):
                cv2.putText(img, f"{names[i]} {'H' if c.removed else ('S' if c.present else '?')}",
                            (8 + i * 128, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (0, 255, 0) if c.removed else (0, 0, 255), 1, cv2.LINE_AA)
                cv2.putText(img, f"r={c.light_ratio:.2f} st={c.stable_frames}",
                            (8 + i * 128, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                            (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(img, f"t={t:.1f}s", (8, 118), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)
            montage.append(img)
            montage_t = n
        last_t = t
        idx += 1
        n += 1

    el = time.perf_counter() - t0
    print(f"processed {len(rows)} frames in {el:.1f}s ({len(rows) / el:.1f} FPS) last t={last_t:.1f}s")

    csv_path = os.path.join(OUT, f"corners_{args.tag}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        head = ["t"]
        for nm in names:
            head += [f"{nm}_ratio", f"{nm}_contrast", f"{nm}_motion", f"{nm}_stable",
                     f"{nm}_present", f"{nm}_changed", f"{nm}_removed", f"{nm}_installed",
                     f"{nm}_done"]
        head += [f"step_{k}" for k in state.steps]
        w.writerow(head)
        w.writerows(rows)
    print("csv ->", csv_path)

    if montage:
        video = os.path.join(OUT, f"montage_{args.tag}.mp4")
        vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 6.0,
                             (montage[0].shape[1], montage[0].shape[0]))
        for img in montage:
            vw.write(img)
        vw.release()
        print("montage ->", video, len(montage), "frames")

    # 首次判出时间
    for i, nm in enumerate(names):
        first_removed = None
        first_done = None
        for row in rows:
            base = 1 + i * 9
            if first_removed is None and row[base + 6]:
                first_removed = row[0]
            if first_done is None and row[base + 8]:
                first_done = row[0]
                break
        print(f"  {nm}: first removed={first_removed} done={first_done}")


if __name__ == "__main__":
    main()

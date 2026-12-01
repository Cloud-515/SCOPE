"""按生产配方 RP01 + 标定 CL01 完整回放参考视频，记录焊环逐环状态时间线。

用法: python tools/_weld_prod_replay.py [--start 0] [--end 88]
输出:
  out/_weld_prod/timeline.csv     每 0.25s 每环状态/证据
  out/_weld_prod/summary.txt      完成时间、缺失环、状态迁移
  out/_weld_prod/rect_*.png       关键帧矫正图 + 环框
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from app.services.engine import EnginePipeline  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402

OUT = os.path.join(ROOT, "out", "_weld_prod")
TARGETS = ["R0C10", "R1C6", "R1C10", "R1C12", "R2C3", "R0C3", "R0C4", "R1C4"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=88.0)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    store = ConfigStore(os.path.join(ROOT, "config"))
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    pipe = EnginePipeline(station, recipe, calib)
    fps = pipe.pipe.fps
    idx = int(round(args.start * fps))
    end = int(round(args.end * fps))
    pipe.seek(idx)
    weld = pipe.pipe.weld
    names = [s.name for s in weld.states]
    i_target = {n: names.index(n) for n in TARGETS}

    prev_state = {n: "idle" for n in names}
    transitions = {n: [] for n in names}
    rows = []
    snaps = {30, 40, 50, 58, 62, 64, 66, 68, 70, 72, 75, 80}
    t0 = time.perf_counter()
    n = 0
    last_log = -1.0
    seq = pipe.pipe.seq
    step_hist = []
    t_last = 0.0
    while idx < end:
        ok, frame = pipe.read()
        if not ok:
            break
        t = idx / fps
        t_last = t
        if (idx - int(round(args.start * fps))) % max(1, args.stride):
            idx += 1
            continue
        pipe.track(frame)
        det = pipe.detect(frame, t)
        n += 1
        if seq is not None:
            st = seq.snapshot()
            cur = st.current
            if not step_hist or step_hist[-1][1] != cur:
                step_hist.append((t, cur))
        for j, nm in enumerate(names):
            s = weld.states[j]
            if s.state != prev_state[nm]:
                transitions[nm].append((round(t, 2), s.state))
                prev_state[nm] = s.state
        if abs(t - last_log) >= 0.24:
            last_log = t
            rows.append([round(t, 2), weld.marked_count, round(weld.ratio, 3)] +
                        [f"{weld.states[i_target[nm]].state}/"
                         f"{weld.states[i_target[nm]].line_ratio:.4f}/"
                         f"{weld.states[i_target[nm]].dark_ratio:.2f}"
                         for nm in TARGETS])
        if int(round(t)) in snaps and abs(t - round(t)) < 0.02:
            img = det["rect"].copy()
            for r in weld.roi.rings:
                poly = cv2.perspectiveTransform(
                    np.float32(r.quad).reshape(-1, 1, 2), weld.roi.H_board).reshape(-1, 2)
                cv2.polylines(img, [np.int32(poly)], True, (0, 200, 0), 1, cv2.LINE_AA)
                cx, cy = poly.mean(axis=0)
                cv2.putText(img, r.name, (int(cx) - 12, int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.3, (0, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(img, f"t={t:.0f}s marked={weld.marked_count}/52", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(OUT, f"rect_{int(round(t)):02d}.png"), img)
            snaps.discard(int(round(t)))
        idx += 1
    el = time.perf_counter() - t0
    print(f"frames={n} elapsed={el:.1f}s ({n/max(1e-6,el):.1f} fps) t_last={t_last:.1f}")

    with open(os.path.join(OUT, "timeline.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["t", "marked", "ratio"] + [f"{nm}:state/line/dark" for nm in TARGETS])
        w.writerows(rows)

    lines = []
    lines.append(f"frames={n} elapsed={el:.1f}s")
    lines.append(f"marked={weld.marked_count}/52 ratio={weld.ratio:.3f}")
    lines.append("step history: " + ", ".join(f"{t:.1f}s->{s}" for t, s in step_hist))
    for nm in names:
        s = weld.states[names.index(nm)]
        if not s.marked:
            lines.append(f"MISSING {nm} state={s.state} line={s.line_ratio:.4f} "
                         f"dark={s.dark_ratio:.3f} glare={s.glare:.3f}")
    for nm in names:
        lines.append(f"{nm}: " + " ".join(f"{t:.1f}:{st}" for t, st in transitions[nm]))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt)


if __name__ == "__main__":
    main()

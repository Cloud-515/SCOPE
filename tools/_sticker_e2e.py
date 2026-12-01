# -*- coding: utf-8 -*-
"""RP01 端到端（app 路径：ST01 + RP01 + CL01）。

用法：
  python tools/_sticker_e2e.py --full             # 整段，打印工步时间线
  python tools/_sticker_e2e.py --start 8 --end 24 # 只看 s1/s2
  python tools/_sticker_e2e.py --full --no-s2     # 基线：s2 停用
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scope.config.store import ConfigStore                    # noqa: E402
from SCOPE_App.app.services.engine import EnginePipeline      # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=88.6)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-s2", action="store_true")
    ap.add_argument("--every", type=int, default=150)
    ap.add_argument("--save", type=str, default="",
                    help="逗号分隔的时刻，渲染带叠加的帧到 out/_sticker_e2e/")
    args = ap.parse_args()

    store = ConfigStore(os.path.join(ROOT, "config"))
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    if args.no_s2:
        for st in recipe.steps:
            if st.id == "s2":
                st.enabled = False
                st.required = False
    print("标定:", calib.info())
    print("s2:", next(s for s in recipe.steps if s.id == "s2").detector)

    eng = EnginePipeline(station, recipe, calib)
    fps = eng.pipe.fps
    i0 = int(args.start * fps)
    i1 = int(args.end * fps)
    eng.seek(i0)

    prev = {}
    t0 = time.perf_counter()
    last_render = None
    n = 0
    saves = [float(x) for x in args.save.split(",") if x.strip()]
    for idx in range(i0, i1):
        ok, frame = eng.read()
        if not ok:
            break
        eng.track(frame)
        det = eng.detect(frame, idx / fps)
        seq = eng.pipe.seq.snapshot()
        n += 1
        if saves and abs(idx / fps - min(saves, key=lambda s: abs(s - idx / fps))) < 0.5 / fps:
            out_dir = os.path.join(ROOT, "out", "_sticker_e2e")
            os.makedirs(out_dir, exist_ok=True)
            img = eng.render(frame, det, fps=0.0, extra="t=%.1f" % (idx / fps))
            path = os.path.join(out_dir, "t%05.1f.png" % (idx / fps))
            import cv2
            cv2.imwrite(path, img)
            print("渲染", path)
        # 工步状态变化时打印
        for row in seq.rows:
            key = row["id"]
            cur = (row["status"], round(float(row["progress"]), 3), row["detail"])
            old = prev.get(key)
            if old is None or old[0] != cur[0]:
                print("t=%5.2f  %-3s %-4s %5.0f%%  %s"
                      % (idx / fps, key, row["status"], row["progress"] * 100, row["detail"]))
                prev[key] = cur
        # 贴纸逐边观测（只在变化时打印，避免刷屏）
        ss = eng.pipe.sticker.states
        sig = tuple((s.count, s.done, s.occluded) for s in ss)
        if last_render != sig:
            print("t=%5.2f  贴纸 %s" % (idx / fps, " | ".join(
                "%s count=%d done=%s occl=%s" % (s.name, s.count, s.done, s.occluded)
                for s in ss)))
            last_render = sig
        if args.every and n % args.every == 0:
            print("  [%4d] t=%5.1f weld=%2d/%d vacuum=%.0f%% s3=%.0f%%"
                  % (idx, idx / fps, eng.pipe.weld.marked_count, len(eng.pipe.weld.states),
                     float(getattr(eng.pipe.vacuum, "progress", 0.0)) * 100,
                     float(eng.pipe.edge_ck.states[0].progress) * 100
                     if getattr(eng.pipe, "edge_ck", None) and eng.pipe.edge_ck.states else 0.0))

    print("\n=== 汇总 t=%.1f..%.1f 帧=%d 用时 %.1fs (%.1f FPS)"
          % (args.start, args.end, n, time.perf_counter() - t0, n / max(1e-6, time.perf_counter() - t0)))
    seq = eng.pipe.seq.snapshot()
    for row in seq.rows:
        print("  %-3s %-4s %5.0f%% %s" % (row["id"], row["status"], row["progress"] * 100,
                                          row["detail"]))
    print("  焊环 %d/%d  吸尘 %s"
          % (eng.pipe.weld.marked_count, len(eng.pipe.weld.states),
             "%d/%d" % (eng.pipe.vacuum.passed_count, eng.pipe.vacuum.valid_count)
             if getattr(eng.pipe.vacuum, "valid_count", 0) else
             "%.0f%%" % (float(getattr(eng.pipe.vacuum, "progress", 0.0)) * 100)))


if __name__ == "__main__":
    main()

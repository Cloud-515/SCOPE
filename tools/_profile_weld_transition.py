"""测量 s3 -> s4 焊环检验激活前后的逐帧耗时（临时诊断）。

跑法与主程序一致：EnginePipeline（ST01 + RP01 + CL01 + 全部叠加层），
从参考帧顺序读视频，逐帧记录跟踪/检测/焊环/渲染耗时，并在焊环首次
active 后继续跑 6 秒，用于对比激活前后的帧耗时。
"""
from __future__ import annotations

import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from app.services.engine import EnginePipeline  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402
from scope.detectors import WeldMarkDetector  # noqa: E402

COUNTERS: dict[str, float] = {}


def _reset() -> None:
    for key in list(COUNTERS):
        COUNTERS[key] = 0.0


def _wrap(obj, name: str, key: str) -> None:
    orig = getattr(obj, name)

    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig(*args, **kwargs)
        finally:
            COUNTERS[key] = COUNTERS.get(key, 0.0) + (time.perf_counter() - t0) * 1000.0
            COUNTERS[key + "_n"] = COUNTERS.get(key + "_n", 0.0) + 1.0

    setattr(obj, name, wrapper)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ecc-off", action="store_true",
                    help="在内存里把 weld_mark 的 ecc_align 置 0（不写盘）")
    args = ap.parse_args()

    _wrap(WeldMarkDetector, "update", "weld")
    _wrap(WeldMarkDetector, "_pad_align", "pad")
    _wrap(WeldMarkDetector, "_warp_info", "warpi")
    _wrap(WeldMarkDetector, "_filter_lines", "lines")
    _wrap(WeldMarkDetector, "_build_base", "base")
    _wrap(cv2, "findTransformECC", "ecc")
    _wrap(cv2, "warpAffine", "warpaff")
    _wrap(cv2, "connectedComponentsWithStats", "cc")

    store = ConfigStore(os.path.join(ROOT, "config"))
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    if station is None or recipe is None or calib is None:
        print("配置缺失")
        return 2
    print("station/recipe/calib:", station.id, recipe.id, calib.id,
          "steps:", [(s.id, s.detector, s.enabled) for s in recipe.steps])
    if args.ecc_off:
        for s in recipe.steps:
            if s.detector == "weld_mark":
                s.params["ecc_align"] = 0
                print("!! 对照：weld_mark.ecc_align = 0（仅本次运行，不写盘）")
    print("rings:", len(calib.to_roi_dict().get("roi_weld_rings", [])))

    pipe = EnginePipeline(station, recipe, calib,
                          hud_flags={"panel": True, "show_rings": True,
                                     "show_zones": True, "show_labels": True})
    fps = pipe.pipe.fps or 30.0
    geom = [g for g in pipe.pipe.weld._geom if g]
    areas = sorted(g["shape"][0] * g["shape"][1] for g in geom)
    print("fps:", fps, "total:", pipe.pipe.total,
          "ref_index:", pipe.pipe.ref_frame_index)
    print("环 patch 像素数 min/median/max:",
          areas[0], areas[len(areas) // 2], areas[-1])
    w = pipe.pipe.weld
    print("调度参数 idle/marked/align/ecc/noise/base/debug:",
          w.idle_stride, w.marked_stride, w.align_stride, w.ecc_period_s,
          w.noise_period_s, w.base_budget, w.keep_debug)
    start = pipe.start_index()
    pipe.seek(start)

    rows: list[dict] = []
    active_at: float | None = None
    idx = start
    wall = time.perf_counter()
    while True:
        ok, frame = pipe.read()
        if not ok:
            break
        t = idx / fps
        _reset()
        t0 = time.perf_counter()
        track_res = pipe.track(frame)
        t1 = time.perf_counter()
        det = pipe.detect(frame, t)
        t2 = time.perf_counter()
        pipe.render(frame, det, fps, "")
        t3 = time.perf_counter()
        state = det["state"]
        s3 = state.steps.get("s3")
        s4 = state.steps.get("s4")
        if active_at is None and s4 is not None and s4.status in ("ing", "ok"):
            active_at = t
        rows.append({
            "idx": idx, "t": t,
            "track": (t1 - t0) * 1000.0,
            "detect": (t2 - t1) * 1000.0,
            "render": (t3 - t2) * 1000.0,
            "weld": COUNTERS.get("weld", 0.0),
            "pad": COUNTERS.get("pad", 0.0),
            "warpi": COUNTERS.get("warpi", 0.0),
            "warpaff": COUNTERS.get("warpaff", 0.0),
            "cc": COUNTERS.get("cc", 0.0),
            "lines": COUNTERS.get("lines", 0.0),
            "base": COUNTERS.get("base", 0.0),
            "ecc": COUNTERS.get("ecc", 0.0),
            "ecc_n": COUNTERS.get("ecc_n", 0.0),
            "marked": pipe.pipe.weld.marked_count,
            "s3": s3.status if s3 else "-",
            "s4": s4.status if s4 else "-",
        })
        idx += 1
        if active_at is not None and t - active_at > 40.0:
            break
    dur = time.perf_counter() - wall
    pipe.pipe.cap.release()

    print(f"\n跑了 {len(rows)} 帧 / {dur:.1f}s 墙钟；"
          f"焊环激活时刻 t={active_at:.1f}s" if active_at else "\n焊环始终未激活")

    def stat(win, key):
        vals = sorted(r[key] for r in win)
        if not vals:
            return 0.0, 0.0
        return sum(vals) / len(vals), vals[int(0.95 * (len(vals) - 1))]

    if active_at is not None:
        before = [r for r in rows if active_at - 3.0 <= r["t"] < active_at]
        after1 = [r for r in rows if active_at <= r["t"] < active_at + 2.0]
        after2 = [r for r in rows if active_at + 2.0 <= r["t"] <= active_at + 6.0]
        print("\n窗口            帧数  detect均值/p95  weld均值/p95  pad均值  warpInfo  cc均值  lines均值  ecc均值  render均值  总帧均值")
        for name, win in (("激活前3s", before), ("激活后0-2s", after1),
                          ("激活后2-6s", after2)):
            if not win:
                continue
            d_m, d_p = stat(win, "detect")
            w_m, w_p = stat(win, "weld")
            p_m, _ = stat(win, "pad")
            wi_m, _ = stat(win, "warpi")
            cc_m, _ = stat(win, "cc")
            l_m, _ = stat(win, "lines")
            e_m, _ = stat(win, "ecc")
            r_m, _ = stat(win, "render")
            tot = sum(r["track"] + r["detect"] + r["render"] for r in win) / len(win)
            print(f"{name:12s} {len(win):5d}  {d_m:7.1f}/{d_p:5.1f}  "
                  f"{w_m:7.1f}/{w_p:5.1f}  {p_m:6.1f}  {wi_m:7.1f}  "
                  f"{cc_m:6.1f}  {l_m:6.1f}  {e_m:6.1f}  {r_m:8.1f}  {tot:8.1f}")

        # 全程每 5 秒一行，观察随已标记环数增加的耗时
        print("\n全程 5 秒汇总（t, 帧数, detect, weld, pad, lines, ecc, render, marked）")
        buckets: dict[int, list[dict]] = {}
        for r in rows:
            buckets.setdefault(int(r["t"]) // 5 * 5, []).append(r)
        for sec in sorted(buckets):
            win = buckets[sec]
            print(f"t={sec:3d}-{sec+4:3d}s n={len(win):4d} "
                  f"detect={sum(r['detect'] for r in win)/len(win):6.1f} "
                  f"weld={sum(r['weld'] for r in win)/len(win):6.1f} "
                  f"pad={sum(r['pad'] for r in win)/len(win):5.1f} "
                  f"lines={sum(r['lines'] for r in win)/len(win):5.1f} "
                  f"ecc={sum(r['ecc'] for r in win)/len(win):5.1f} "
                  f"render={sum(r['render'] for r in win)/len(win):5.1f} "
                  f"marked={win[-1]['marked']}")

        print("\n逐秒（t, 帧数, detect ms, weld ms, pad ms, lines ms, ecc ms, render ms, 已标记环）")
        secs: dict[int, list[dict]] = {}
        for r in rows:
            if active_at - 4.0 <= r["t"] <= active_at + 6.0:
                secs.setdefault(int(r["t"]), []).append(r)
        for sec in sorted(secs):
            win = secs[sec]
            mark = " <== 激活" if active_at is not None and sec == int(active_at) else ""
            print(f"t={sec:3d}s n={len(win):3d} "
                  f"detect={sum(r['detect'] for r in win)/len(win):6.1f} "
                  f"weld={sum(r['weld'] for r in win)/len(win):6.1f} "
                  f"pad={sum(r['pad'] for r in win)/len(win):5.1f} "
                  f"lines={sum(r['lines'] for r in win)/len(win):5.1f} "
                  f"ecc={sum(r['ecc'] for r in win)/len(win):5.1f} "
                  f"render={sum(r['render'] for r in win)/len(win):6.1f} "
                  f"marked={win[-1]['marked']}{mark}")

        # 单帧最慢的 10 帧
        worst = sorted(rows, key=lambda r: r["detect"] + r["render"], reverse=True)[:10]
        print("\n最慢 10 帧：")
        for r in worst:
            print(f"  t={r['t']:6.1f}s detect={r['detect']:6.1f} "
                  f"weld={r['weld']:6.1f} pad={r['pad']:5.1f} "
                  f"lines={r['lines']:5.1f} base={r['base']:5.1f} "
                  f"ecc={r['ecc']:5.1f}(n={int(r['ecc_n'])}) "
                  f"render={r['render']:5.1f} s4={r['s4']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""彩色 / 黑白回放 A/B：同一段视频、同一配方，逐帧记录工步进度。

用法：
  python tools/mono_replay.py [帧数]
输出：
  out/mono_test/ab_color.csv
  out/mono_test/ab_mono.csv
  out/mono_test/ab_summary.json

说明：这是“决策级”对比；黑白回放用 MonoCapture 把 BGR 压成灰度，
不是真实黑白相机的灵敏度/锐度，不能替代真机试验。
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from scope.config import ConfigStore, compile_plan
from scope.pipeline import PipelineConfig, ScopePipeline

OUT = Path("out/mono_test")


def run(mono: bool, frames: int, source: str = "参考视频.mp4") -> list[dict]:
    store = ConfigStore("config")
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration(station.calibration_id)
    plan = compile_plan(recipe)
    cfg = PipelineConfig(
        video=source,
        source=source,
        roi_data=calib.to_roi_dict(),
        detector_params=recipe.detector_params(),
        step_plan=plan,
        ref_time=calib.reference_time,
        warmup_frames=int(recipe.runtime.warmup_frames),
        stride=1,
        mono=mono,
    )
    pipe = ScopePipeline(cfg)
    pipe.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    rows: list[dict] = []
    last_sig = None
    for i in range(frames):
        ok, frame = pipe.cap.read()
        if not ok:
            break
        pipe.tracker.update(frame)
        m = pipe.tracker.frame_to_ref_matrix()
        t = i / max(1.0, pipe.fps)
        _rect, _cst, _est, _rst, state, vac = pipe.process(frame, m, t)
        sig = tuple((r["id"], r["status"], round(float(r["progress"]), 3))
                    for r in state.rows)
        # 每 15 帧记一次；状态变化立即记
        if i % 15 == 0 or sig != last_sig:
            rows.append({
                "t": round(t, 3), "current": state.current,
                "finished": int(state.finished), "vac": round(float(vac), 4),
                "rows": json.dumps(state.rows, ensure_ascii=False),
            })
            last_sig = sig
        if i % 300 == 0:
            print(f"  {'mono' if mono else 'color'} {i}/{frames} t={t:.0f}s "
                  f"current={state.current}")
    return rows


def main() -> None:
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 1800
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for mono, name in ((False, "color"), (True, "mono")):
        print(f"run {name} ...")
        rows = run(mono, frames)
        path = OUT / f"ab_{name}.csv"
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["t", "current", "finished",
                                                   "vac", "rows"])
            writer.writeheader()
            writer.writerows(rows)
        final = rows[-1] if rows else {}
        summary[name] = {
            "frames": frames,
            "last_t": final.get("t"),
            "finished": final.get("finished"),
            "rows": json.loads(final["rows"]) if final.get("rows") else [],
        }
        print(f"  wrote {path}")
    with open(OUT / "ab_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("wrote", OUT / "ab_summary.json")
    for name in ("color", "mono"):
        print(f"\n[{name}]")
        for r in summary.get(name, {}).get("rows", []):
            print(f"  {r['id']} {r['status']:4s} {r['progress']:.2f} {r['detail']}")


if __name__ == "__main__":
    main()

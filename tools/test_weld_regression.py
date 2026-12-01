"""焊环逐环回归：记录每个环首次标记时间、weld 耗时，并与基线对比。

用法::

    python tools/test_weld_regression.py --save
    python tools/test_weld_regression.py --compare --tolerance 1.0

基线文件默认 out/weld_regression.json。工具只读配置/视频，不写配方。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))

from scope.config import ConfigStore
from app.services.engine import EnginePipeline


def run(video: str | None, max_seconds: float | None) -> dict:
    store = ConfigStore(ROOT / "config")
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    if video:
        from dataclasses import replace
        station = replace(station, camera=replace(station.camera, fallback_file=video))
    pipe = EnginePipeline(station, recipe, calib)
    p = pipe.pipe
    cap = p.cap
    fps = p.fps or 30.0
    # ScopePipeline 构造时读完参考帧后停在中途，必须显式回到起始帧。
    if not pipe.is_live:
        pipe.seek(pipe.start_index())
    weld = p.weld
    times: list[float] = []
    original_update = weld.update

    def timed_update(*args, **kwargs):
        t0 = time.perf_counter()
        result = original_update(*args, **kwargs)
        if kwargs.get("active", True):
            times.append((time.perf_counter() - t0) * 1000.0)
        return result

    weld.update = timed_update
    ring_names = [s.name for s in weld.states]
    marked_at = [0.0] * len(ring_names)
    evidence_at = [0.0] * len(ring_names)
    premature_contact = 0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        if max_seconds is not None and t > max_seconds:
            break
        pipe.track(frame)
        pipe.detect(frame, t)
        for i, st in enumerate(weld.states):
            if st.marked and not marked_at[i]:
                marked_at[i] = float(st.marked_at or t)
                evidence_at[i] = float(weld._candidate_t[i] or 0.0)
                if st.contact or weld._state[i] == "contact":
                    premature_contact += 1
        idx += 1
    cap.release()
    marked = [{"i": i, "name": name, "t": round(marked_at[i], 3),
               "evidence_t": round(evidence_at[i], 3),
               "marked": bool(marked_at[i])}
              for i, name in enumerate(ring_names)]
    valid = [m["t"] for m in marked if m["marked"]]
    params = {}
    step = recipe.step_by_key("weld")
    if step is not None:
        params = dict(step.params or {})
    return {
        "schema": 1,
        "video": str(video or station.camera.fallback_file),
        "frames": idx,
        "marked": len(valid),
        "total": len(marked),
        "first_mark_s": round(min(valid), 3) if valid else 0.0,
        "last_mark_s": round(max(valid), 3) if valid else 0.0,
        "premature_contact_marks": premature_contact,
        "ring_marks": marked,
        "weld_ms": {
            "count": len(times),
            "mean": round(statistics.mean(times), 3) if times else 0.0,
            "median": round(statistics.median(times), 3) if times else 0.0,
            "p95": round(sorted(times)[int(len(times) * 0.95)] if times else 0.0, 3),
            "max": round(max(times), 3) if times else 0.0,
        },
        "params": params,
    }


def compare(current: dict, baseline: dict, tolerance: float) -> bool:
    ok = True
    if current["marked"] != current["total"]:
        print(f"FAIL 标记数 {current['marked']}/{current['total']}")
        ok = False
    if current.get("premature_contact_marks", 0):
        print(f"FAIL contact 中确认 {current['premature_contact_marks']} 环")
        ok = False
    old = {r["name"]: r for r in baseline.get("ring_marks", [])}
    new = {r["name"]: r for r in current.get("ring_marks", [])}
    for name, ref in old.items():
        cur = new.get(name)
        if cur is None:
            print(f"FAIL 缺少环 {name}")
            ok = False
            continue
        if bool(ref.get("marked")) != bool(cur.get("marked")):
            print(f"FAIL {name} 标记状态 {ref.get('marked')} -> {cur.get('marked')}")
            ok = False
            continue
        if ref.get("marked") and abs(float(ref.get("t", 0)) - float(cur.get("t", 0))) > tolerance:
            print(f"FAIL {name} 标记时间 {ref.get('t')} -> {cur.get('t')}")
            ok = False
    old_ms = baseline.get("weld_ms") or {}
    new_ms = current.get("weld_ms") or {}
    if old_ms.get("p95") and new_ms.get("p95", 0) > old_ms["p95"] * 1.25:
        print(f"WARN weld P95 {old_ms['p95']} -> {new_ms['p95']}ms")
    print(f"{'PASS' if ok else 'FAIL'} 标记 {current['marked']}/{current['total']} · "
          f"首笔 {current['first_mark_s']}s · 末笔 {current['last_mark_s']}s · "
          f"weld mean {new_ms.get('mean')}ms P95 {new_ms.get('p95')}ms")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="焊环逐环回归")
    ap.add_argument("--video", default=None)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--tolerance", type=float, default=1.0,
                    help="逐环标记时间容差（秒）")
    ap.add_argument("--json", default=str(ROOT / "out" / "weld_regression.json"))
    args = ap.parse_args()

    result = run(args.video, args.max_seconds)
    print(f"标记 {result['marked']}/{result['total']} · "
          f"首笔 {result['first_mark_s']}s · 末笔 {result['last_mark_s']}s · "
          f"contact中确认 {result.get('premature_contact_marks', 0)} · "
          f"weld mean {result['weld_ms']['mean']}ms "
          f"P95 {result['weld_ms']['p95']}ms "
          f"max {result['weld_ms']['max']}ms")
    path = Path(args.json)
    if args.save:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        print(f"已写入基线 {path}")
    if args.compare:
        if not path.exists():
            print(f"FAIL 基线不存在：{path}（先 --save）")
            return 2
        baseline = json.loads(path.read_text(encoding="utf-8"))
        return 0 if compare(result, baseline, args.tolerance) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""产线等价 A/B：EnginePipeline（ST01+RP01+CL01）off vs head_gate。"""
from __future__ import annotations

import copy
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "SCOPE_App") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.store import ConfigStore  # noqa: E402
from app.services.engine import EnginePipeline  # noqa: E402


def run(mode: str):
    store = ConfigStore(os.path.join(ROOT, "config"))
    station = store.load_station("ST01")
    recipe = copy.deepcopy(store.load_recipe("RP01"))
    calib = store.load_calibration("CL01")
    if station is None or recipe is None or calib is None:
        raise SystemExit("缺 ST01/RP01/CL01")
    for st in recipe.steps:
        if st.detector == "dust_coverage":
            st.params.update({
                "tool_mode": mode,
                "head_stride": 1,
                "head_conf_min": 0.85,
                "head_gate_frames": 2,
                "head_gate_hold_s": 0.3,
                "head_gate_use_rows": 1,
                "head_gate_row_pad": 1,
            })
    ep = EnginePipeline(station, recipe, calib)
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(ep.pipe.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    end = min(n, int(82 * fps))
    last_print = -5.0
    vac_done_t = None
    dust_id = None
    # 找 dust step id
    if ep.pipe.seq is not None:
        for sid, s in ep.pipe.seq.steps.items():
            if getattr(s, "detector", "") == "dust_coverage":
                dust_id = sid
                break
    for idx in range(end):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.track(frame)
        det = ep.detect(frame, t)
        st = det.get("state")
        dust = st.steps.get(dust_id) if (st is not None and dust_id) else None
        if dust is not None and dust.status in ("ok", "ng"):
            if vac_done_t is None:
                vac_done_t = t
        if t - last_print >= 5.0:
            last_print = t
            parts = []
            if st is not None:
                for sid, s in st.steps.items():
                    parts.append(f"{sid}:{s.status}/{s.progress:.2f}")
            print(f"[{mode}] t={t:5.1f} " + " | ".join(parts)
                  + f" | vac_cov={det.get('vac_cov', 0):.3f}"
                  + f" dust={getattr(dust, 'status', '-')}")
    p = ep.pipe
    print(f"[{mode}] END frames={end} vac_cov={p.vacuum.coverage:.4f} "
          f"passed={p.vacuum.passed_count} done={p.vacuum.done} "
          f"dust_status={getattr(dust, 'status', '-')} "
          f"dust_done_at={getattr(dust, 'done_at', 0.0):.1f} "
          f"first_ok_t={vac_done_t}")
    try:
        p.cap.release()
    except Exception:
        pass
    return (p.vacuum.coverage, p.vacuum.passed_count, p.vacuum.done,
            getattr(dust, "status", "-"), getattr(dust, "done_at", 0.0))


def main() -> None:
    a = run("off")
    b = run("head_gate")
    print("off", a)
    print("head_gate", b)


if __name__ == "__main__":
    main()


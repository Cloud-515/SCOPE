#!/usr/bin/env python
"""s4 解锁时机试验：after_progress(need) 并输出逐环最终状态。"""
from __future__ import annotations

import copy
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "SCOPE_App")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scope.config.store import ConfigStore  # noqa: E402
from app.services.engine import EnginePipeline  # noqa: E402


def run(mode: str, need: float) -> None:
    store = ConfigStore(os.path.join(ROOT, "config"))
    recipe = copy.deepcopy(store.load_recipe("RP01"))
    for st in recipe.steps:
        if st.id == "s4":
            st.gate.mode = mode
            st.gate.need = need
    ep = EnginePipeline(store.load_station("ST01"), recipe,
                        store.load_calibration("CL01"))
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(ep.pipe.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    s4_t = None
    states = {}
    for idx in range(n):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.track(frame)
        det = ep.detect(frame, t)
        st = det.get("state")
        if st is not None:
            states = st.steps
            s4 = states.get("s4")
            if s4_t is None and s4 is not None and s4.status != "wait":
                s4_t = t
    w = ep.pipe.weld
    print(f"== {mode} need={need} s4_active_at={s4_t}")
    print(f"ratio={w.ratio:.3f} done={w.done}")
    for row in range(len(w.row_names) if hasattr(w, "row_names") else 4):
        pass
    rows = {}
    for s in w.states:
        rows.setdefault(s.row, []).append(s)
    for r in sorted(rows):
        ss = rows[r]
        n_mark = sum(1 for s in ss if s.marked)
        print(f"  row{r}: {n_mark}/{len(ss)}")
        for s in ss:
            if not s.marked:
                print(f"    {s.name} state={s.state} line={s.line_ratio:.3f} "
                      f"dark={s.dark_ratio:.3f} preink={int(s.preink)}")
    print("  s4 detail:", getattr(states.get("s4"), "detail", "-"))
    ep.pipe.cap.release()


if __name__ == "__main__":
    run("after_progress", 0.85)

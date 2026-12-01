#!/usr/bin/env python
"""s4 从 0s 就激活（绕过顺序门），看焊环检测本身还能不能到 52/52。"""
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


def main() -> None:
    store = ConfigStore(os.path.join(ROOT, "config"))
    recipe = copy.deepcopy(store.load_recipe("RP01"))
    s4 = next(s for s in recipe.steps if s.id == "s4")
    s4.gate.mode = "at_start"
    print("s4 gate:", s4.gate.mode)
    ep = EnginePipeline(store.load_station("ST01"), recipe,
                        store.load_calibration("CL01"))
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(ep.pipe.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    states = {}
    last = -5.0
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
        if t - last >= 10.0:
            last = t
            s = states.get("s4")
            print(f"t={t:5.1f} s4={getattr(s, 'status', '-')}"
                  f"/{getattr(s, 'progress', 0):.2f} "
                  f"rings={ep.pipe.weld.ratio:.3f} {getattr(s, 'detail', '')}")
    w = ep.pipe.weld
    rows = {}
    for s in w.states:
        rows.setdefault(s.row, []).append(s)
    for r in sorted(rows):
        ss = rows[r]
        print(f"row{r}: {sum(1 for s in ss if s.marked)}/{len(ss)}")
    print("final", w.ratio, w.done, getattr(states.get("s4"), "started_at", None))
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()

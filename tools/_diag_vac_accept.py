"""最终验收：生产入口 0~88s，打印 s5 用户可见 detail 与关键指标。"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from app.services.engine import EnginePipeline  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402


def main() -> int:
    store = ConfigStore(os.path.join(ROOT, "config"))
    pipe = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                          store.load_calibration("CL01"), hud_flags={})
    vac = pipe.pipe.vacuum
    print("audio:", vac.audio_gate.info() if vac.audio_gate else "none")
    idx = pipe.start_index()
    pipe.seek(idx)
    fps = pipe.pipe.fps or 30.0
    marks = []
    prev = set()
    nxt = 69.0
    while idx < int(round(88.0 * fps)):
        ok, frame = pipe.read()
        if not ok:
            break
        t = idx / fps
        pipe.track(frame)
        det = pipe.detect(frame, t)
        cur = {i for i in range(len(vac.ring_rects)) if vac._ring_visited[i]}
        for i in sorted(cur - prev):
            marks.append((t, vac.ring_labels[i]))
        prev = cur
        if t >= nxt:
            st = det["state"].steps.get("s5")
            print(f"[{t:5.1f}s] s5={st.status} p={st.progress:.3f} "
                  f"rings={vac.passed_count}/{vac.valid_count} "
                  f"done={vac.done} | {st.detail}")
            nxt += 1.0
        idx += 1
    print("first", marks[0] if marks else None)
    print("last", marks[-1] if marks else None)
    print("by70", sum(1 for t, _ in marks if t < 70.0),
          "by81", sum(1 for t, _ in marks if t <= 81.0),
          "after81", sum(1 for t, _ in marks if t > 81.0))
    print("missed", [n for n, _ in vac.missed_zones])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

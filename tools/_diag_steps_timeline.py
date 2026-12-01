"""诊断：逐秒打印 s4/s5 工步状态、焊环计数、吸尘环计数与吸尘内部状态。"""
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
    idx = pipe.start_index()
    pipe.seek(idx)
    fps = pipe.pipe.fps or 30.0
    next_print = 0.0
    while idx < pipe.pipe.total:
        ok, frame = pipe.read()
        if not ok:
            break
        t = idx / fps
        pipe.track(frame)
        det = pipe.detect(frame, t)
        st = det["state"].steps
        if t >= next_print:
            s4, s5 = st.get("s4"), st.get("s5")
            weld = pipe.pipe.weld
            vac = pipe.pipe.vacuum
            print(f"[{t:5.1f}s] s4={s4.status:4s}/{s4.progress:.3f} "
                  f"weld={weld.marked_count}/{len(weld.states)} done={weld.done} | "
                  f"s5={s5.status:4s}/{s5.progress:.3f} "
                  f"ring={vac.passed_count}/{vac.valid_count} "
                  f"base={int(vac._ring_base_ready)} "
                  f"warm={len(vac._global_warm)} "
                  f"cov={vac.coverage:.3f}", flush=True)
            next_print += 1.0
        idx += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

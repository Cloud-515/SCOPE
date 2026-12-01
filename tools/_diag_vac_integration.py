"""v6 集成调试：打印检测器内部的工具门控状态。"""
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
    print("tool_mode", vac.tool_mode, "tool", vac.tool is not None,
          "needs_ref", vac.needs_ref)
    idx = pipe.start_index()
    pipe.seek(idx)
    fps = pipe.pipe.fps or 30.0
    nxt = 50.0
    while idx < int(round(70.5 * fps)):
        ok, frame = pipe.read()
        if not ok:
            break
        t = idx / fps
        pipe.track(frame)
        det = pipe.detect(frame, t)
        if t >= nxt:
            st = det["state"].steps.get("s5")
            print(f"[{t:5.2f}s] s5={st.status:4s} locked={vac._tool_locked} "
                  f"in_board={vac._tool_in_board} conf={vac._tool_conf:.2f} "
                  f"tip_ref={None if vac._tool_tip is None else tuple(round(v) for v in vac._tool_tip)} "
                  f"tip_rect={None if vac._tool_tip_rect is None else tuple(round(v) for v in vac._tool_tip_rect)} "
                  f"seen={vac._tool_seen_s:.2f} "
                  f"base_ok={int(vac._ring_base_ok.sum())}/52 "
                  f"rings={vac.passed_count}/{vac.valid_count} "
                  f"{vac.tool.last_info if vac.tool else ''}")
            nxt += 0.5
        idx += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

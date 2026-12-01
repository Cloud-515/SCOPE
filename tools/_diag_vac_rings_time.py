"""诊断：当前 v4 焊环探针模式下 52 个焊环的首次点亮时刻。

输出每环 first_visit 的相对时间（相对 s5 激活）以及绝对视频时间，
用于确认“吸嘴还没接触面板就点亮一批环”的窗口。
"""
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
    print(f"ring_mode={vac.ring_mode} rings={len(vac.ring_rects)} "
          f"cover_need={vac.cover_need} confirm={vac.ring_confirm} "
          f"base_frames={vac.ring_base_frames} settle={vac.settle_s}")
    idx = pipe.start_index()
    pipe.seek(idx)
    fps = pipe.pipe.fps or 30.0
    prev = set()
    active_t = None
    base_t = None
    ever = set()
    for _ in range(pipe.pipe.total):
        ok, frame = pipe.read()
        if not ok:
            break
        t = idx / fps
        pipe.track(frame)
        det = pipe.detect(frame, t)
        st = det["state"].steps.get("s5")
        s5_active = st is not None and st.status in ("ing", "ok", "ng")
        if s5_active and active_t is None:
            active_t = t
            print(f"[{t:6.2f}s] s5 激活")
        if vac.ring_mode:
            ready = bool(vac._ring_base_ready)
            if ready and base_t is None:
                base_t = t
                print(f"[{t:6.2f}s] 基线冻结（激活后 {t - (active_t or t):.2f}s）"
                      f" warm={len(vac._global_warm)}")
            cur = {i for i in range(len(vac.ring_rects)) if vac._ring_visited[i]}
            new = cur - prev
            for i in sorted(new):
                ever.add(i)
                print(f"[{t:6.2f}s] +{vac.ring_labels[i]:5s} "
                      f"覆盖 {vac.passed_count}/{vac.valid_count} "
                      f"可接触={ready}")
            prev = cur
        idx += 1
    print("\n最终", f"{vac.passed_count}/{vac.valid_count}", "done", vac.done)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

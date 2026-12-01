"""在 31~34s 保存未画线环的 raw/line/evidence，定位早期假候选来源。"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))
from app.services.engine import EnginePipeline  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402

OUT = os.path.join(ROOT, "out", "_weld_prod")
store = ConfigStore(os.path.join(ROOT, "config"))
pipe = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                      store.load_calibration("CL01"))
weld = pipe.pipe.weld
weld.keep_debug = 1
fps = pipe.pipe.fps
pipe.seek(0)
names = ["R3C0", "R3C1", "R3C2", "R2C0", "R2C1"]
idx_of = {n: next(j for j, r in enumerate(weld.roi.rings) if r.name == n) for n in names}
snaps = {64.5, 65.5, 66.0, 66.5, 67.0}
for idx in range(int(round(67.5 * fps))):
    ok, frame = pipe.read()
    if not ok:
        break
    t = idx / fps
    pipe.track(frame)
    pipe.detect(frame, t)
    tt = round(t, 1)
    if tt in snaps and abs(t - tt) < 0.02:
        print(f"\n=== t={tt:.1f}s marked={weld.marked_count} ===")
        for n in names:
            j = idx_of[n]
            st = weld.states[j]
            print(f"  {n}: state={st.state} line={st.line_ratio:.4f} dark={st.dark_ratio:.3f} "
                  f"dbg={weld._dbg[j]}")
            if n == "R3C0" and weld._evidence[j] is not None:
                ev = weld._evidence[j]
                pers = ev >= 5
                info = weld._align_info[j] or weld._base[j]
                region = info["region"]
                dt = cv2.distanceTransform(region.astype(np.uint8),
                                           cv2.DIST_L2, 3)
                ok = weld._filter_lines(pers, region, info.get("grad"), dt, False)
                nc, lc, sc, cc = cv2.connectedComponentsWithStats(
                    pers.astype(np.uint8), 8)
                print(f"    PERS: pixels={int(pers.sum())} kept={int(ok.sum())} "
                      f"comps={nc-1}")
                for kk in range(1, nc):
                    x, y, bw, bh, area = sc[kk]
                    comp = lc[y:y + bh, x:x + bw] == kk
                    dtt = cv2.distanceTransform(comp.astype(np.uint8),
                                                cv2.DIST_L2, 3)
                    print(f"      comp area={area} len={max(bw,bh)} "
                          f"thick={area/max(1,max(bw,bh)):.1f} "
                          f"at=({cc[kk][0]:.0f},{cc[kk][1]:.0f}) "
                          f"dtmax={dtt.max():.1f}")
            panels = []
            for arr, lab in ((weld._last_base[j], "base"), (weld._last_cur[j], "cur"),
                             (weld._last_raw[j], "raw"), (weld._last_line[j], "line"),
                             (weld._evidence[j], "ev")):
                if arr is None:
                    continue
                a = arr if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8)
                a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
                a = cv2.resize(a, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
                cv2.putText(a, lab, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (0, 255, 255), 1)
                panels.append(a)
            if panels:
                h = max(p.shape[0] for p in panels)
                panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0,
                                             cv2.BORDER_CONSTANT, value=0)
                          for p in panels]
                cv2.imwrite(OUT + rf"\early_{n}_{tt:.1f}.png", np.hstack(panels))
print("done")

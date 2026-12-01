"""调试：73~82s 生产检测器为何漏掉下排环。"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from app.services.engine import EnginePipeline  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402

WATCH = ["R3C0", "R3C5", "R2C0", "R2C5", "R1C0"]


def main() -> int:
    store = ConfigStore(os.path.join(ROOT, "config"))
    pipe = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                          store.load_calibration("CL01"), hud_flags={})
    vac = pipe.pipe.vacuum
    idxs = {r.name: i for i, r in enumerate(vac.roi.rings)}
    print("audio", vac.audio_gate.info() if vac.audio_gate else None)
    print("watch idx", {n: idxs[n] for n in WATCH})
    idx = pipe.start_index()
    pipe.seek(idx)
    fps = pipe.pipe.fps or 30.0
    nxt = 72.5
    while idx < int(round(82.0 * fps)):
        ok, frame = pipe.read()
        if not ok:
            break
        t = idx / fps
        pipe.track(frame)
        det = pipe.detect(frame, t)
        if t >= nxt:
            rect = det["rect"]
            hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
            s_all = hsv[:, :, 1]
            v_all = hsv[:, :, 2]
            g = float(np.percentile(v_all, 90)) / max(1.0, vac._ring_g0)
            print(f"[{t:5.2f}s] audio={int(vac._audio_on)} base_ok={int(vac._ring_base_ok.sum())}/52 "
                  f"g={g:.2f} rings={vac.passed_count}/52")
            for name in WATCH:
                i = idxs[name]
                x, y, w, h = vac.ring_rects[i]
                cur = v_all[y:y + h, x:x + w]
                b = vac._ring_base[i]
                if b is None:
                    print(f"   {name}: no base")
                    continue
                bm = float(np.median(b)); cm = float(np.median(cur))
                rel = (cm / max(1.0, bm)) / max(1e-3, g)
                vn = cur.astype(np.float32) / max(1e-3, g)
                diff = float((np.abs(vn - b.astype(np.float32))
                              > vac.ring_diff_thr).mean())
                dark = (float((vn < 0.7 * bm).mean())
                        - float((b < 0.7 * bm).mean()))
                neutral = ((s_all[y:y + h, x:x + w] <= 45) &
                           (cur >= 90) & (cur <= 205))
                nfrac = float(neutral.mean())
                changed = neutral & (np.abs(cur.astype(np.float32)
                                            - b.astype(np.float32)) > 20)
                thick = 0.0
                if changed.any():
                    dist = cv2.distanceTransform(changed.astype(np.uint8),
                                                 cv2.DIST_L2, 3)
                    thick = float(dist.max())
                print(f"   {name}: rel={rel:.2f} diff={diff:.2f} dark={dark:.2f} "
                      f"nfrac={nfrac:.2f}/{vac._ring_neutral_base[i]:.2f} "
                      f"thick={thick:.1f} occ={vac._ring_occ[i]} "
                      f"visited={int(vac._ring_visited[i])}")
            nxt += 1.0
        idx += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

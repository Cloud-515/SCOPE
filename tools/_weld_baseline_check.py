"""看生产回放开头（0~2s）建立的每环基线是否干净。"""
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
os.makedirs(OUT, exist_ok=True)
store = ConfigStore(os.path.join(ROOT, "config"))
pipe = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                      store.load_calibration("CL01"))
fps = pipe.pipe.fps
pipe.seek(0)
weld = pipe.pipe.weld
for idx in range(int(round(2.0 * fps))):
    ok, frame = pipe.read()
    if not ok:
        break
    pipe.track(frame)
    pipe.detect(frame, idx / fps)
print("base built:", sum(b is not None for b in weld._base), "/52")
print("base times: built after frame? warmup done")

tiles = []
for i, r in enumerate(weld.roi.rings):
    b = weld._base[i]
    if b is None:
        continue
    x0, y0, x1, y1 = weld._geom[i]["x0"], weld._geom[i]["y0"], \
        weld._geom[i]["x1"], weld._geom[i]["y1"]
    cur = b["base"]
    vis = cv2.resize(np.clip(cur, 0, 255).astype(np.uint8), None, fx=4, fy=4,
                     interpolation=cv2.INTER_NEAREST)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    cv2.putText(vis, f"{r.name} pmed={b['pmed']:.0f}",
                (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
    tiles.append(vis)
hmax = max(t.shape[0] for t in tiles)
wmax = max(t.shape[1] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, wmax - t.shape[1],
                            cv2.BORDER_CONSTANT, value=0) for t in tiles]
rows = []
for rr in range(weld.roi.ring_rows):
    rows.append(np.hstack(tiles[rr * weld.roi.ring_cols:(rr + 1) * weld.roi.ring_cols]))
cv2.imwrite(os.path.join(OUT, "baseline_montage.png"), np.vstack(rows))
print("saved")

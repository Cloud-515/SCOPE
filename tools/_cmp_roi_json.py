import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def summarize(path):
    d = json.load(open(os.path.join(ROOT, path), encoding="utf-8-sig"))
    print("\n==", path, "keys", sorted(d.keys())[:12])
    print("  reference_time", d.get("reference_time"),
          "rectified_size", d.get("rectified_size"))
    mb = d.get("roi_main_board") or {}
    print("  main_board quad", mb.get("quad"))
    rings = d.get("roi_weld_rings") or []
    print("  rings", len(rings))
    if rings:
        ys = {}
        for r in rings:
            row = int(r.get("row", r.get("extra", {}).get("row", 0)))
            q = np.asarray(r.get("quad"), np.float32)
            ys.setdefault(row, []).append(q[:, 1].mean())
        for row in sorted(ys):
            print(f"   row{row} ref-y mean {np.mean(ys[row]):.1f}")


summarize("config/roi.json")
summarize("config/roi_auto.json")

import json
import sys

import cv2
import numpy as np


def geom(path):
    d = json.load(open(path, encoding="utf-8-sig"))
    groups = {g["name"]: g for g in d["groups"]}
    board = np.asarray(groups["main_board"]["rois"][0]["quad"], np.float32)
    rw, rh = d.get("rectified_size", (1300, 430))
    dst = np.asarray([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], np.float32)
    H = cv2.getPerspectiveTransform(board, dst)
    print("\n==", path, "ref_t", d.get("reference_time"))
    ys = {}
    for r in groups["weld_rings"]["rois"]:
        p = cv2.perspectiveTransform(
            np.asarray(r["quad"], np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
        c = p.mean(axis=0)
        row = int(r["extra"]["row"])
        ys.setdefault(row, []).append((c[1], c[0]))
    for row in sorted(ys):
        a = np.asarray(ys[row])
        print(f"  row{row} y {a[:, 0].min():.1f}..{a[:, 0].max():.1f} "
              f"mean {a[:, 0].mean():.1f}")


for p in ("config/calib/CL01.json", "config/calib/CL01.json.bak",
          "config/calib/CL01.json.before_edge_fix",
          "config/calib/CL01.json.before_sticker"):
    try:
        geom(p)
    except Exception as e:
        print(p, "ERR", e)

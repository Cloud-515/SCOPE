"""用 52 个焊环中心拟合 CL01(15s) -> roi.json(26.4s) 的相似变换。"""
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_rings(path):
    d = json.load(open(os.path.join(ROOT, path), encoding="utf-8-sig"))
    rings = d.get("roi_weld_rings")
    if rings is None:
        g = {x["name"]: x for x in d["groups"]}["weld_rings"]["rois"]
        rings = g
    out = {}
    for r in rings:
        if "name" in r:
            name = r["name"]
        else:
            name = f"R{int(r['row'])}C{int(r['col'])}"
        q = np.asarray(r["quad"], np.float32)
        out[name] = q.mean(axis=0)
    return out


a = load_rings("config/calib/CL01.json")
b = load_rings("config/roi.json")
names = sorted(set(a) & set(b))
src = np.asarray([a[n] for n in names], np.float32)
dst = np.asarray([b[n] for n in names], np.float32)
M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
print("pairs", len(names))
print("M\n", M)
pred = cv2.transform(src.reshape(-1, 1, 2), M).reshape(-1, 2)
err = np.linalg.norm(pred - dst, axis=1)
print("residual mean", err.mean(), "p90", np.percentile(err, 90), "max", err.max())
print("scale", np.hypot(M[0, 0], M[1, 0]), "rot_deg",
      np.degrees(np.arctan2(M[1, 0], M[0, 0])))
print("trans", M[0, 2], M[1, 2])

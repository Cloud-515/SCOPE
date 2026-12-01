"""拟合 CL01(15s) -> roi.json(26.4s) 的单应，并验证环框角点残差。"""
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    return json.load(open(os.path.join(ROOT, path), encoding="utf-8-sig"))


def ring_map_roi(d):
    out = {}
    for r in d["roi_weld_rings"]:
        out[f"R{int(r['row'])}C{int(r['col'])}"] = np.asarray(r["quad"], np.float32)
    return out


def ring_map_cl01(d):
    rings = {g["name"]: g for g in d["groups"]}["weld_rings"]["rois"]
    return {r["name"]: np.asarray(r["quad"], np.float32) for r in rings}


a = load("config/calib/CL01.json")
b = load("config/roi.json")
ra, rb = ring_map_cl01(a), ring_map_roi(b)
names = sorted(set(ra) & set(rb))
src = np.asarray([ra[n].mean(axis=0) for n in names], np.float32)
dst = np.asarray([rb[n].mean(axis=0) for n in names], np.float32)
H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
print("H\n", H)
pred = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
err = np.linalg.norm(pred - dst, axis=1)
print("center residual mean %.2f p90 %.2f max %.2f" %
      (err.mean(), np.percentile(err, 90), err.max()))
# 环框四角残差
errs = []
for n in names:
    p = cv2.perspectiveTransform(ra[n].reshape(-1, 1, 2), H).reshape(-1, 2)
    errs.extend(np.linalg.norm(p - rb[n], axis=1).tolist())
errs = np.asarray(errs)
print("corner residual mean %.2f p90 %.2f max %.2f" %
      (errs.mean(), np.percentile(errs, 90), errs.max()))
# 主工作面
ba = np.asarray({g["name"]: g for g in a["groups"]}["main_board"]["rois"][0]["quad"],
                np.float32)
bb = np.asarray(b["roi_main_board"]["quad"], np.float32)
pb = cv2.perspectiveTransform(ba.reshape(-1, 1, 2), H).reshape(-1, 2)
print("board quad H(CL01)\n", np.round(pb, 1))
print("board quad roi.json\n", np.round(bb, 1))
print("board corner diff", np.linalg.norm(pb - bb, axis=1).round(2))

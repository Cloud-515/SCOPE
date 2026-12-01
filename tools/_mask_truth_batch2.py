#!/usr/bin/env python
"""按“蒙版=真吸尘器区域 / tip_label=真接触点”复核第二批。"""
from __future__ import annotations

import json
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "vacuum_head_labels_batch2")


def load_mask(rel: str, fw: int, fh: int):
    if not rel:
        return None
    p = os.path.join(OUT, rel)
    if not os.path.isfile(p):
        return None
    m = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape[1] != fw or m.shape[0] != fh:
        m = cv2.resize(m, (fw, fh), interpolation=cv2.INTER_NEAREST)
    return m


def main() -> None:
    meta = json.load(open(os.path.join(OUT, "candidates.json"),
                          encoding="utf-8"))
    labels = json.load(open(os.path.join(OUT, "labels.json"),
                            encoding="utf-8"))["labels"]
    cands = {str(c["cand_id"]): c for c in meta["candidates"]}
    fw, fh = meta.get("frame_size") or [1920, 1080]
    # 按帧合并蒙版和 tip_label
    by_frame: dict[int, dict] = {}
    for cid, lab in labels.items():
        c = cands.get(cid, {})
        fr = int(c.get("frame", 0))
        e = by_frame.setdefault(fr, {"masks": [], "tips": []})
        m = load_mask(lab.get("mask", ""), fw, fh)
        if m is not None:
            e["masks"].append(m)
        tl = lab.get("tip_label")
        if tl:
            e["tips"].append((float(tl[0]), float(tl[1])))
    frame_truth = {}
    for fr, e in by_frame.items():
        mask = None
        if e["masks"]:
            mask = np.zeros((fh, fw), np.uint8)
            for m in e["masks"]:
                mask = cv2.bitwise_or(mask, m)
        tip = None
        if e["tips"]:
            xs = [p[0] for p in e["tips"]]
            ys = [p[1] for p in e["tips"]]
            tip = (float(np.median(xs)), float(np.median(ys)))
        frame_truth[fr] = (mask, tip)
    print("frame cand_id lab stage covBox covMask dTip  tip_err")
    for fr in sorted(by_frame):
        mask, true_tip = frame_truth[fr]
        if mask is None:
            continue
        for cid, c in cands.items():
            if int(c.get("frame", 0)) != fr:
                continue
            lab = labels.get(cid, {})
            y = lab.get("label")
            b = c.get("bbox")
            if not b:
                continue
            x, yy, w, h = [int(round(float(v))) for v in b]
            x0, y0 = max(0, x), max(0, yy)
            x1, y1 = min(fw, x + w), min(fh, yy + h)
            sub = mask[y0:y1, x0:x1] > 0
            ma = float((mask > 0).sum())
            cov_box = float(sub.sum()) / max(1.0, (x1 - x0) * (y1 - y0))
            cov_mask = float(sub.sum()) / max(1.0, ma)
            d = ""
            if true_tip and c.get("tip"):
                d = f"{math.hypot(c['tip'][0]-true_tip[0], c['tip'][1]-true_tip[1]):.1f}"
            print(f"f={fr} #{cid:>2} y={y} {c.get('stage'):5s} "
                  f"covBox={cov_box:.2f} covMask={cov_mask:.2f} "
                  f"dTip={d} tip={c.get('tip')} trueTip={true_tip}")
        print("  truth mask bbox",
              cv2.boundingRect((mask > 0).astype(np.uint8)),
              "pmask", int((mask > 0).sum()))


if __name__ == "__main__":
    main()

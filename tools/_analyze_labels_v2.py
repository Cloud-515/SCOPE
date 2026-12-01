#!/usr/bin/env python
"""汇总两批标注：规则复核 + 尖端真值误差。"""
from __future__ import annotations

import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIRS = ["out/vacuum_head_labels", "out/vacuum_head_labels_batch2"]


def load(d: str):
    with open(os.path.join(ROOT, d, "candidates.json"), "r",
              encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(ROOT, d, "labels.json"), "r",
              encoding="utf-8") as f:
        labels = json.load(f).get("labels", {})
    cands = {str(c["cand_id"]): c for c in meta.get("candidates", [])}
    return meta, labels, cands


def rule_positive(c: dict) -> bool:
    f = c.get("features", {}) or {}
    reason = str(c.get("reject_reason", "") or "")
    if reason:
        return False
    hd = f.get("hand_dist")
    if hd is None or float(hd) > 240.0:
        return False
    st = str(c.get("stage", ""))
    if st == "head":
        ba = f.get("band_area")
        return ba is not None and float(ba) >= 450.0
    return True


def main() -> None:
    all_tips = []
    for d in DIRS:
        p = os.path.join(ROOT, d)
        if not os.path.isfile(os.path.join(p, "labels.json")):
            print(f"== {d}: no labels.json")
            continue
        meta, labels, cands = load(d)
        ids = sorted(labels, key=lambda k: int(k))
        ok = sum(1 for k in ids if labels[k].get("label") == 1)
        ng = sum(1 for k in ids if labels[k].get("label") == 0)
        masks = sum(1 for k in ids if labels[k].get("mask"))
        tips = sum(1 for k in ids if labels[k].get("tip_label"))
        print(f"\n== {d}")
        print(f"labels={len(ids)} ok={ok} ng={ng} mask={masks} tip={tips}")
        tp = fp = fn = tn = 0
        bad = []
        for k in ids:
            c = cands.get(k, {})
            y = int(labels[k].get("label", -1))
            pred = 1 if rule_positive(c) else 0
            if y == 1 and pred == 1:
                tp += 1
            elif y == 1 and pred == 0:
                fn += 1
                bad.append(("FN", k, c.get("stage"),
                            c.get("reject_reason"),
                            (c.get("features") or {}).get("hand_dist"),
                            (c.get("features") or {}).get("band_area")))
            elif y == 0 and pred == 1:
                fp += 1
                bad.append(("FP", k, c.get("stage"),
                            c.get("reject_reason"),
                            (c.get("features") or {}).get("hand_dist"),
                            (c.get("features") or {}).get("band_area")))
            else:
                tn += 1
        print(f"rule: TP={tp} FP={fp} FN={fn} TN={tn} "
              f"precision={tp/max(1,tp+fp):.3f} "
              f"recall={tp/max(1,tp+fn):.3f}")
        for b in bad:
            print("  ", b)
        # ---- 尖端误差
        print("tip errors (label vs detector):")
        for k in ids:
            tl = labels[k].get("tip_label")
            c = cands.get(k, {})
            dt = c.get("tip")
            if not tl or not dt:
                continue
            dx = float(tl[0]) - float(dt[0])
            dy = float(tl[1]) - float(dt[1])
            dist = math.hypot(dx, dy)
            all_tips.append(dist)
            print(f"  #{k:>2} lab={labels[k].get('label')} "
                  f"stage={c.get('stage'):5s} "
                  f"label=({tl[0]:.0f},{tl[1]:.0f}) "
                  f"det=({dt[0]:.0f},{dt[1]:.0f}) "
                  f"d={dist:.1f} dx={dx:+.1f} dy={dy:+.1f}")
    if all_tips:
        all_tips.sort()
        n = len(all_tips)
        print(f"\nTIP total n={n} mean={sum(all_tips)/n:.1f}px "
              f"median={all_tips[n//2]:.1f}px "
              f"p90={all_tips[int(n*0.9)]:.1f}px "
              f"max={all_tips[-1]:.1f}px")


if __name__ == "__main__":
    main()

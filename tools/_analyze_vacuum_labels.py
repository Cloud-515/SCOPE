#!/usr/bin/env python
"""分析吸尘头人工标注：复核图 + 候选特征统计。"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.vacuum_head_label import (  # noqa: E402
    imread_mask_u, imwrite_u, render_sheet,
)


def load_mask(path: str, frame_size) -> np.ndarray | None:
    if not path:
        return None
    m = imread_mask_u(path)
    if m is None:
        return None
    fw, fh = int(frame_size[0]), int(frame_size[1])
    if m.shape[1] != fw or m.shape[0] != fh:
        m = cv2.resize(m, (fw, fh), interpolation=cv2.INTER_NEAREST)
    return m


def bbox_metrics(mask: np.ndarray, bbox) -> dict:
    if mask is None:
        return {}
    H, W = mask.shape[:2]
    x, y, w, h = [int(round(float(v))) for v in bbox]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return {"mask_area": int((mask > 0).sum()), "cover_bbox": 0.0,
                "inside_mask": 0.0}
    sub = mask[y0:y1, x0:x1] > 0
    mask_area = float((mask > 0).sum())
    in_box = float(sub.sum())
    cover_bbox = in_box / max(1.0, float((x1 - x0) * (y1 - y0)))
    inside_mask = in_box / max(1.0, mask_area)
    ys, xs = np.nonzero(mask)
    if len(xs):
        mb = [float(xs.min()), float(ys.min()),
              float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]
    else:
        mb = None
    return {"mask_area": int(mask_area), "mask_bbox": mb,
            "cover_bbox": round(cover_bbox, 3),
            "inside_mask": round(inside_mask, 3)}


def tip_metric(mask: np.ndarray | None, tip) -> dict:
    if mask is None or not tip:
        return {}
    H, W = mask.shape[:2]
    tx, ty = int(round(float(tip[0]))), int(round(float(tip[1])))
    tx = max(0, min(W - 1, tx))
    ty = max(0, min(H - 1, ty))
    hit = int(mask[ty, tx] > 0)
    if (mask > 0).any():
        dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
        d = float(dist[ty, tx])
    else:
        d = -1.0
    return {"tip_in_mask": hit, "tip_dist_mask": round(d, 1)}


def main() -> None:
    out = os.path.join(ROOT, "out", "vacuum_head_labels")
    with open(os.path.join(out, "candidates.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(out, "labels.json"), "r", encoding="utf-8") as f:
        labels = json.load(f).get("labels", {})
    frame_size = meta.get("frame_size") or [1920, 1080]
    cands = {str(c["cand_id"]): c for c in meta.get("candidates", [])}
    # ---- 生成带标注/蒙版的复核图
    sheets: dict[int, list[dict]] = {}
    for c in meta.get("candidates", []):
        sheets.setdefault(int(c.get("sheet", 1)), []).append(c)
    lab_dir = os.path.join(out, "sheets_labeled")
    os.makedirs(lab_dir, exist_ok=True)
    for s, chunk in sorted(sheets.items()):
        img = render_sheet(chunk, labels, s - 1, meta.get("sheets", 1),
                           out, frame_size)
        imwrite_u(os.path.join(lab_dir, f"sheet_{s:03d}.jpg"), img)
    print(f"复核图: {lab_dir}")

    rows = []
    for cid in sorted(cands, key=lambda k: int(k)):
        c = cands[cid]
        lab = labels.get(cid, {})
        y = lab.get("label", None)
        if y is None:
            continue
        m = load_mask(os.path.join(out, lab.get("mask", "")), frame_size) \
            if lab.get("mask") else None
        met = bbox_metrics(m, c.get("bbox")) if m is not None else {}
        tmet = tip_metric(m, c.get("tip"))
        f = c.get("features", {}) or {}
        rows.append({
            "id": int(cid), "label": int(y), "stage": c.get("stage"),
            "score": float(c.get("score", 0)), "frame": c.get("frame"),
            "t": c.get("t"), "tip": c.get("tip"), "bbox": c.get("bbox"),
            "band_area": f.get("band_area"), "tube_len": f.get("tube_len"),
            "grey_frac": f.get("grey_frac"), "tube_width": f.get("tube_width"),
            "hand_dist": f.get("hand_dist"), "head_area": f.get("head_area"),
            "motion": f.get("motion"), **met, **tmet,
        })

    print("\nid lab stage  score  band  tube  grey  tw   hand  head  motion  covBox inside tipIn tipDist")
    for r in rows:
        def fmt(v, n=1):
            return "-" if v is None else f"{float(v):.{n}f}"
        print(f"{r['id']:2d} {r['label']}  {r['stage']:5s} "
              f"{r['score']:.2f}  {fmt(r.get('band_area'),0):>5s} "
              f"{fmt(r.get('tube_len'),0):>4s} {fmt(r.get('grey_frac'),2):>5s} "
              f"{fmt(r.get('tube_width'),0):>3s} {fmt(r.get('hand_dist'),0):>5s} "
              f"{fmt(r.get('head_area'),0):>5s} {fmt(r.get('motion'),2):>5s} "
              f"{fmt(r.get('cover_bbox'),2):>5s} {fmt(r.get('inside_mask'),2):>5s} "
              f"{r.get('tip_in_mask', '-'):>5} {fmt(r.get('tip_dist_mask'),0):>5s}")

    # ---- 单特征阈值扫描（仅作调参参考，避免过拟合）
    feats = ["score", "band_area", "tube_len", "grey_frac", "tube_width",
             "hand_dist", "head_area", "motion"]
    print("\n单特征最佳阈值（36 个候选，仅参考）:")
    for key in feats:
        vals = [r for r in rows if r.get(key) is not None]
        if len(vals) < 10:
            continue
        arr = sorted(set(round(float(r[key]), 2) for r in vals))
        best = None
        for thr in arr:
            for direction in ("<=", ">="):
                if direction == "<=":
                    pred = [1 if float(r[key]) <= thr else 0 for r in vals]
                else:
                    pred = [1 if float(r[key]) >= thr else 0 for r in vals]
                acc = sum(1 for r, p in zip(vals, pred)
                          if p == r["label"]) / len(vals)
                if best is None or acc > best[0]:
                    best = (acc, thr, direction)
        print(f"  {key:10s} acc={best[0]*100:5.1f}%  "
              f"{best[2]} {best[1]}")

    # ---- 按阶段统计
    print("\n按阶段:")
    for stage in ("head", "tube", "band"):
        sub = [r for r in rows if r["stage"] == stage]
        if not sub:
            continue
        pos = [r for r in sub if r["label"] == 1]
        neg = [r for r in sub if r["label"] == 0]
        print(f"  {stage:5s} n={len(sub):2d} correct={len(pos):2d} "
              f"wrong={len(neg):2d} precision={len(pos)/len(sub)*100:5.1f}%")
        for key in ("score", "hand_dist", "band_area", "head_area",
                    "tube_width", "motion"):
            pv = [float(r[key]) for r in pos if r.get(key) is not None]
            nv = [float(r[key]) for r in neg if r.get(key) is not None]
            if pv and nv:
                print(f"    {key:10s} pos_med={np.median(pv):7.1f} "
                      f"neg_med={np.median(nv):7.1f}")
    with open(os.path.join(out, "label_analysis.json"), "w",
              encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"\n明细: {os.path.join(out, 'label_analysis.json')}")


if __name__ == "__main__":
    main()

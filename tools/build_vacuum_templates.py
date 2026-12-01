#!/usr/bin/env python
"""从人工标注的蒙版/尖端生成吸尘器多姿态模板 profile。

输入：``--labels`` 指向 ``out/vacuum_head_labels_batch2`` 这类目录，
里面有 ``candidates.json`` / ``labels.json``，labels 里每个候选有
``mask``（机体区域）和 ``tip_label``（吸嘴接触点）。

输出：目录 ``config/tools/vacuum_body_profile``：
- ``profile.json``：模板列表（图片路径、tip 偏移、band_center 偏移、bbox）
- ``tNN.png`` / ``tNN_mask.png``：模板图 + 机体蒙版

模板匹配在 ``VacuumHeadDetector`` 里做：CCORR_NORMED + mask，匹配后要求
模板的胶带中心落在候选胶带中心 ``template_gate_px`` 内，避免匹配到画面里
另一处相似结构；CCORR 无匹配时用 SQDIFF 兜底。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.vacuum_head_label import imread_mask_u, imwrite_u  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="生成吸尘器多姿态模板")
    ap.add_argument("--labels", default="out/vacuum_head_labels_batch2",
                    help="标注目录（含 candidates.json / labels.json）")
    ap.add_argument("--out", default="config/tools/vacuum_body_profile",
                    help="输出目录")
    ap.add_argument("--margin", type=int, default=8,
                    help="模板 bbox 外扩 px")
    args = ap.parse_args()
    lab_dir = os.path.abspath(os.path.join(ROOT, args.labels))
    out_dir = os.path.abspath(os.path.join(ROOT, args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(lab_dir, "candidates.json"), "r",
              encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(lab_dir, "labels.json"), "r",
              encoding="utf-8") as f:
        labels = json.load(f).get("labels", {})
    cands = {str(c["cand_id"]): c for c in meta.get("candidates", [])}
    fw, fh = meta.get("frame_size") or [1920, 1080]
    video = meta.get("video") or os.path.join(ROOT, "参考视频.mp4")

    # ---- 按帧合并蒙版和 tip
    by_frame: dict[int, dict] = {}
    for cid, lab in labels.items():
        c = cands.get(cid, {})
        fr = int(c.get("frame", 0))
        e = by_frame.setdefault(fr, {"masks": [], "tips": []})
        rel = lab.get("mask", "")
        if rel:
            p = os.path.join(lab_dir, rel)
            if os.path.isfile(p):
                m = imread_mask_u(p)
                if m is not None:
                    if m.shape[1] != fw or m.shape[0] != fh:
                        m = cv2.resize(m, (fw, fh),
                                       interpolation=cv2.INTER_NEAREST)
                    e["masks"].append(m)
        tl = lab.get("tip_label")
        if tl:
            e["tips"].append([float(tl[0]), float(tl[1])])

    cap = cv2.VideoCapture(video)
    templates = []
    for fr in sorted(by_frame):
        e = by_frame[fr]
        if not e["masks"] or not e["tips"]:
            continue
        mask = np.zeros((fh, fw), np.uint8)
        for m in e["masks"]:
            mask = cv2.bitwise_or(mask, m)
        tip = [float(np.median([p[0] for p in e["tips"]])),
               float(np.median([p[1] for p in e["tips"]]))]
        # 该帧真候选（蒙版覆盖率最高）的胶带中心
        best_c = None
        for c in cands.values():
            if int(c.get("frame", 0)) != fr or not c.get("band_center"):
                continue
            b = c.get("bbox")
            if not b:
                continue
            x, y, w, h = [int(round(float(v))) for v in b]
            sub = mask[max(0, y):min(fh, y + h),
                       max(0, x):min(fw, x + w)] > 0
            cov = float(sub.sum()) / max(1.0, float((mask > 0).sum()))
            if best_c is None or cov > best_c[0]:
                best_c = (cov, c)
        if best_c is None or best_c[0] < 0.4:
            continue
        ys, xs = np.nonzero(mask)
        if len(xs) < 50:
            continue
        x0, y0 = int(xs.min()), int(ys.min())
        x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
        m = max(0, int(args.margin))
        x0, y0 = max(0, x0 - m), max(0, y0 - m)
        x1, y1 = min(fw, x1 + m), min(fh, y1 + m)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, frame = cap.read()
        if not ok:
            continue
        patch = frame[y0:y1, x0:x1].copy()
        mpatch = mask[y0:y1, x0:x1].copy()
        if patch.size == 0 or mpatch.size == 0:
            continue
        band = best_c[1]["band_center"]
        t = {
            "id": len(templates),
            "frame": int(fr),
            "bbox": [int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
            "tip": [float(tip[0] - x0), float(tip[1] - y0)],
            "band_off": [float(band[0] - x0), float(band[1] - y0)],
            "cover": float(best_c[0]),
        }
        img_name = f"t{len(templates):02d}.png"
        mask_name = f"t{len(templates):02d}_mask.png"
        imwrite_u(os.path.join(out_dir, img_name), patch)
        imwrite_u(os.path.join(out_dir, mask_name), mpatch)
        t["image"] = img_name
        t["mask"] = mask_name
        templates.append(t)
        print(f"  t{len(templates) - 1:02d} f={fr} bbox={t['bbox']} "
              f"tip={t['tip']} band={t['band_off']} cover={t['cover']:.2f}")
    cap.release()
    profile = {
        "version": 1,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "video": video,
        "frame_size": [int(fw), int(fh)],
        "labels": lab_dir,
        "templates": templates,
    }
    with open(os.path.join(out_dir, "profile.json"), "w",
              encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)
    print(f"\n模板 {len(templates)} 个 -> {os.path.join(out_dir, 'profile.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

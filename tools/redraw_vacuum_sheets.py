#!/usr/bin/env python
"""按现有 candidates.json 重画候选裁剪图和框定图（不改候选 ID / 标注）。"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.vacuum_head_label import (  # noqa: E402
    CROP_SIZE, crop_square, draw_on_crop, frame_at, imwrite_u,
    render_sheet,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="重画吸尘头框定图")
    ap.add_argument("--dir", default="out/vacuum_head_labels_batch3")
    args = ap.parse_args()
    out = os.path.abspath(os.path.join(ROOT, args.dir))
    with open(os.path.join(out, "candidates.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    labels = {}
    lp = os.path.join(out, "labels.json")
    if os.path.isfile(lp):
        with open(lp, "r", encoding="utf-8") as f:
            labels = json.load(f).get("labels", {})
    video = meta.get("video") or os.path.join(ROOT, "参考视频.mp4")
    cap = cv2.VideoCapture(video)
    frames = {}
    for c in meta.get("candidates", []):
        fr = int(c.get("frame", 0))
        if fr not in frames:
            frames[fr] = frame_at(cap, fr)
        frame = frames[fr]
        if frame is None:
            continue
        crop, ctx = crop_square(frame, c["bbox"], margin=0.35,
                                size=CROP_SIZE)
        draw_on_crop(crop, c, *ctx)
        rel = c.get("crop") or os.path.join(
            "crops", f"cand_{int(c['cand_id']):04d}.jpg")
        imwrite_u(os.path.join(out, rel), crop)
    cap.release()
    sheets = {}
    for c in meta.get("candidates", []):
        sheets.setdefault(int(c.get("sheet", 1)), []).append(c)
    for s, chunk in sorted(sheets.items()):
        img = render_sheet(chunk, labels, s - 1, meta.get("sheets", 1),
                           out, meta.get("frame_size"))
        imwrite_u(os.path.join(out, "sheets", f"sheet_{s:03d}.jpg"), img)
    print(f"已重画 {len(meta.get('candidates', []))} 个候选，"
          f"{len(sheets)} 张框定图 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

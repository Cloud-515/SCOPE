#!/usr/bin/env python
"""工具识别/定位离线评测：对象 top-1、尖端误差、轴向角误差、OK/NG 一致率。

用法::

    python tools/eval_tool_target.py --labels out/vacuum_head_labels_batch2
    python tools/eval_tool_target.py --labels out/vacuum_head_labels_batch3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.tool_profile import ToolProfile  # noqa: E402
from scope.tool_target import ToolHeadDetector  # noqa: E402


def load_mask(rel, base, fw, fh):
    if not rel:
        return None
    p = os.path.join(base, rel)
    if not os.path.isfile(p):
        return None
    m = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape[1] != fw or m.shape[0] != fh:
        m = cv2.resize(m, (fw, fh), interpolation=cv2.INTER_NEAREST)
    return m


def ang_diff(a, b):
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def main() -> int:
    ap = argparse.ArgumentParser(description="工具识别/定位离线评测")
    ap.add_argument("--labels", action="append", required=True,
                    help="标注目录，可重复")
    ap.add_argument("--profile", default="config/tools/vacuum.json")
    ap.add_argument("--out", default="out/eval_tool_target.json")
    args = ap.parse_args()
    prof = ToolProfile.load(os.path.join(ROOT, args.profile))
    det = ToolHeadDetector(prof)
    report = {}
    for lab_dir in args.labels:
        base = os.path.abspath(os.path.join(ROOT, lab_dir))
        with open(os.path.join(base, "candidates.json"), "r",
                  encoding="utf-8") as f:
            meta = json.load(f)
        with open(os.path.join(base, "labels.json"), "r",
                  encoding="utf-8") as f:
            labels = json.load(f).get("labels", {})
        cands = {str(c["cand_id"]): c for c in meta.get("candidates", [])}
        fw, fh = meta.get("frame_size") or [1920, 1080]
        video = meta.get("video") or os.path.join(ROOT, "参考视频.mp4")
        # 按帧合并蒙版 / tip / 标签
        by_frame: dict[int, dict] = {}
        for cid, lab in labels.items():
            c = cands.get(cid, {})
            fr = int(c.get("frame", 0))
            e = by_frame.setdefault(fr, {"masks": [], "tips": [], "cands": []})
            m = load_mask(lab.get("mask", ""), base, fw, fh)
            if m is not None:
                e["masks"].append(m)
            if lab.get("tip_label"):
                e["tips"].append([float(v) for v in lab["tip_label"]])
            e["cands"].append((cid, c, lab))
        cap = cv2.VideoCapture(video)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        rows = []
        for fr in sorted(by_frame):
            e = by_frame[fr]
            mask = None
            if e["masks"]:
                mask = np.zeros((fh, fw), np.uint8)
                for m in e["masks"]:
                    mask = cv2.bitwise_or(mask, m)
            true_tip = (float(np.median([p[0] for p in e["tips"]])),
                        float(np.median([p[1] for p in e["tips"]]))) \
                if e["tips"] else None
            # 真候选（旧候选里蒙版覆盖最高）→ 轴向真值
            true_c = None
            for cid, c, lab in e["cands"]:
                if mask is None or not c.get("bbox"):
                    continue
                x, y, w, h = [int(round(float(v))) for v in c["bbox"]]
                sub = mask[max(0, y):min(fh, y + h),
                           max(0, x):min(fw, x + w)] > 0
                cov = float(sub.sum()) / max(1.0, float((mask > 0).sum()))
                if true_c is None or cov > true_c[0]:
                    true_c = (cov, c)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
            ok, frame = cap.read()
            if not ok:
                continue
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            st = det.detect(frame, hsv, gray, t=fr / fps, frame_idx=fr)
            # 对象层：所有候选（含 band/tube）按分数取 top-1；尖端仍是 head-only
            obj = det.candidates(frame, hsv, gray, t=fr / fps, frame_idx=fr,
                                 include_rejects=False, refine=True)
            obj_best = max(obj, key=lambda c: c.score) if obj else None
            best = ({"bbox": obj_best.bbox, "stage": obj_best.stage,
                     "score": obj_best.score, "tip": obj_best.tip}
                    if obj_best is not None else {})
            top_cov = 0.0
            top_cov_box = 0.0
            if mask is not None and best.get("bbox"):
                x, y, w, h = [int(round(float(v))) for v in best["bbox"]]
                sub = mask[max(0, y):min(fh, y + h),
                           max(0, x):min(fw, x + w)] > 0
                top_cov = float(sub.sum()) / max(1.0, float((mask > 0).sum()))
                top_cov_box = float(sub.sum()) / max(
                    1.0, float(sub.shape[0] * sub.shape[1]))
            stage = str(best.get("stage", ""))
            # band/tube 候选框只圈胶带/管身，mask 覆盖率天然低；
            # 只要候选框大部分落在真机体上，也算对象命中
            top1 = bool(top_cov >= 0.4 or
                        (stage in ("band", "tube") and top_cov_box >= 0.5))
            tip_err = None
            if st.tip is not None and true_tip is not None:
                tip_err = float(math.hypot(st.tip[0] - true_tip[0],
                                           st.tip[1] - true_tip[1]))
            axis_err = None
            if (true_c is not None and true_c[0] >= 0.4
                    and true_c[1].get("band_center") and true_tip
                    and st.tip is not None
                    and st.visibility in ("tip_visible", "tip_inferred")):
                v = np.array([true_tip[0] - float(true_c[1]["band_center"][0]),
                              true_tip[1] - float(true_c[1]["band_center"][1])],
                             float)
                n = float(np.linalg.norm(v))
                if n > 1e-6:
                    ta = math.degrees(math.atan2(v[1], v[0]))
                    axis_err = ang_diff(st.angle_deg, ta)
            user_lab = None
            if true_c is not None:
                for cid, c, lab in e["cands"]:
                    if c is true_c[1]:
                        user_lab = lab.get("label")
                        break
            pred_ok = bool(tip_err is not None and tip_err <= 30.0)
            agree = None if user_lab is None else int(pred_ok == (user_lab == 1))
            rows.append(dict(frame=fr, top1=top1, top_cov=top_cov,
                             top_cov_box=top_cov_box,
                             tip_err=tip_err, axis_err=axis_err,
                             user_label=user_lab, pred_ok=pred_ok,
                             agree=agree, visibility=st.visibility,
                             tip_source=st.tip_source, loc=False))
        cap.release()
        tips = sorted(r["tip_err"] for r in rows if r["tip_err"] is not None)
        axes = sorted(r["axis_err"] for r in rows if r["axis_err"] is not None)
        agr = [r["agree"] for r in rows if r["agree"] is not None]
        n = len(rows)
        top1n = sum(1 for r in rows if r["top1"])
        summary = {
            "frames": n,
            "top1": top1n,
            "top1_rate": top1n / max(1, n),
            "tip_n": len(tips),
            "tip_median": tips[len(tips) // 2] if tips else None,
            "tip_p90": tips[int(len(tips) * 0.9)] if tips else None,
            "tip_max": tips[-1] if tips else None,
            "axis_n": len(axes),
            "axis_median": axes[len(axes) // 2] if axes else None,
            "axis_p90": axes[int(len(axes) * 0.9)] if axes else None,
            "ok_agree": sum(agr) / len(agr) if agr else None,
            "rows": rows,
        }
        report[lab_dir] = summary
        print(f"\n== {lab_dir}")
        print(f"frames={n} top1={top1n}/{n} ({top1n / max(1, n) * 100:.1f}%)")
        if tips:
            print(f"tip n={len(tips)} median={summary['tip_median']:.1f} "
                  f"p90={summary['tip_p90']:.1f} max={summary['tip_max']:.1f}")
        if axes:
            print(f"axis n={len(axes)} median={summary['axis_median']:.1f}° "
                  f"p90={summary['axis_p90']:.1f}°")
        if agr:
            print(f"OK/NG agree={summary['ok_agree'] * 100:.1f}% "
                  f"({len(agr)} 帧)")
        for r in rows:
            tip_s = ("-" if r["tip_err"] is None
                     else f"{r['tip_err']:.1f}")
            axis_s = ("-" if r["axis_err"] is None
                      else f"{r['axis_err']:.1f}")
            print(f"  f={r['frame']} top1={int(r['top1'])} "
                  f"covM={r['top_cov']:.2f} covB={r['top_cov_box']:.2f} "
                  f"tip={tip_s} axis={axis_s} "
                  f"vis={r['visibility']} user={r['user_label']} "
                  f"predOK={int(r['pred_ok'])} agree={r['agree']}")
    with open(os.path.join(ROOT, args.out), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n写入 {os.path.join(ROOT, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

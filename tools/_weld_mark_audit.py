"""审计检测器的逐环点亮：保存点亮前 0.7s 与点亮后 +0.5/+2/+5s 的焊环图。

用法: python tools/_weld_mark_audit.py
输出 out/_weld_audit/
  rings.csv                 ring / before / mark / after 时刻与帧号
  <ring>_before.png / _p05.png / _p2.png / _p5.png
  rowN.png                  每行 13 环 × 4 个时刻的拼图
"""
from __future__ import annotations

import csv
import os
import sys
from collections import deque

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from app.services.engine import EnginePipeline  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402

OUT = os.path.join(ROOT, "out", "_weld_audit")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    store = ConfigStore(os.path.join(ROOT, "config"))
    pipe = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                          store.load_calibration("CL01"))
    weld = pipe.pipe.weld
    roi = weld.roi
    geom = weld._geom
    fps = pipe.pipe.fps
    n = len(roi.rings)
    buf = [deque(maxlen=45) for _ in range(n)]
    mark = [None] * n
    before = [None] * n
    after = [dict() for _ in range(n)]
    marks = [None] * n
    ref_bgr = cv2.imread(os.path.join(ROOT, "out", "_weld_cl01", "rect_30.5.png"))
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY) if ref_bgr is not None else None
    pipe.seek(0)
    for idx in range(int(88 * fps)):
        ok, frame = pipe.read()
        if not ok:
            break
        t = idx / fps
        pipe.track(frame)
        det = pipe.detect(frame, t)
        gray = cv2.cvtColor(det["rect"], cv2.COLOR_BGR2GRAY)
        for i, g in enumerate(geom):
            if g is None:
                continue
            crop = gray[g["y0"]:g["y1"], g["x0"]:g["x1"]].copy()
            buf[i].append((t, idx, crop))
            st = weld.states[i]
            if st.marked and mark[i] is None:
                mark[i] = (t, idx)
                marks[i] = st.marked_at
                cands = [q for q in buf[i] if q[0] <= t - 0.7]
                if cands:
                    before[i] = cands[-1]
            if mark[i] is not None:
                dt = t - mark[i][0]
                for off in (0.5, 2.0, 5.0):
                    if off not in after[i] and dt >= off:
                        after[i][off] = (t, idx, crop)
        if idx % 300 == 0:
            print(f"t={t:5.1f}s marked={weld.marked_count}/52")

    rows = []
    tiles_rows = []
    for i, r in enumerate(roi.rings):
        name = r.name
        def save(tag, rec):
            if rec is None:
                return None
            t, ix, crop = rec
            img = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            img = cv2.resize(img, None, fx=5, fy=5,
                             interpolation=cv2.INTER_NEAREST)
            cv2.putText(img, f"{name} {tag} {t:.2f}s f{ix}", (3, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            cv2.imwrite(os.path.join(OUT, f"{name}_{tag}.png"), img)
            return img
        b = save("before", before[i])
        ref_rec = None
        if ref_gray is not None and geom[i] is not None:
            g = geom[i]
            ref_rec = (30.5, int(round(30.5 * fps)),
                       ref_gray[g["y0"]:g["y1"], g["x0"]:g["x1"]])
        save("ref", ref_rec)
        a05 = save("p05", after[i].get(0.5))
        a2 = save("p2", after[i].get(2.0))
        a5 = save("p5", after[i].get(5.0))
        rows.append({
            "ring": name,
            "ref_t": 30.5,
            "ref_frame": int(round(30.5 * fps)),
            "before_t": round(before[i][0], 2) if before[i] else "",
            "before_frame": before[i][1] if before[i] else "",
            "mark_t": round(mark[i][0], 2) if mark[i] else "",
            "mark_frame": mark[i][1] if mark[i] else "",
            "marked_at": round(marks[i], 2) if marks[i] else "",
            "p05_t": round(after[i][0.5][0], 2) if 0.5 in after[i] else "",
            "p2_t": round(after[i][2.0][0], 2) if 2.0 in after[i] else "",
            "p5_t": round(after[i][5.0][0], 2) if 5.0 in after[i] else "",
        })
        tiles = [b, a05, a2, a5]
        if any(x is None for x in tiles):
            h = max((x.shape[0] for x in tiles if x is not None), default=180)
            w = max((x.shape[1] for x in tiles if x is not None), default=240)
            tiles = [x if x is not None else np.zeros((h, w, 3), np.uint8)
                     for x in tiles]
        tiles_rows.append((roi.rings[i].extra.get("row", i // roi.ring_cols),
                           np.hstack(tiles)))

    with open(os.path.join(OUT, "rings.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    for rr in range(roi.ring_rows):
        tiles = [t for row, t in tiles_rows if row == rr]
        if not tiles:
            continue
        h = max(x.shape[0] for x in tiles)
        w = max(x.shape[1] for x in tiles)
        tiles = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, w - x.shape[1],
                                    cv2.BORDER_CONSTANT, value=0) for x in tiles]
        cv2.imwrite(os.path.join(OUT, f"row{rr}.png"), np.vstack(tiles))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

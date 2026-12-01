"""实验：逐环惰性基线（每环独立采集，环被手/工具挡着时不采样）。

对比 68s 统一基线实验，验证 69s 的批量误点亮是否来自“基线被手污染”。
"""
from __future__ import annotations

import os
import sys
from collections import deque

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.schema import coerce_params  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

BASE_N = 12
MOTION_THR = 0.05
START_T = 66.0


def main() -> int:
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    recipe = store.load_recipe("RP01")
    roi = RoiConfig(calib.to_roi_dict())
    params = {}
    for s in recipe.steps:
        if s.step_key() == "vacuum":
            params = dict(s.params or {})
    clean, _ = coerce_params("dust_coverage", params)
    # 只取需要的几个参数
    rel_gain = float(clean.get("ring_rel_gain", 0.75))
    dark_delta = float(clean.get("ring_dark_delta", 0.30))
    diff_frac = float(clean.get("ring_diff_frac", 0.30))
    diff_thr = int(clean.get("ring_diff_thr", 25))
    confirm = int(clean.get("ring_confirm", 3))
    margin = int(clean.get("ring_margin", 2))
    print("params", rel_gain, dark_delta, diff_frac, diff_thr, confirm)

    rects = []
    for r in roi.rings:
        x, y, w, h = r.rect_in(roi.H_board)
        rects.append((max(0, x - margin), max(0, y - margin), w + 2 * margin, h + 2 * margin))
    n = len(rects)
    bufs = [deque(maxlen=BASE_N) for _ in range(n)]
    bases = [None] * n
    prev = [None] * n
    occ = [0] * n
    visited = [False] * n
    labels = [r.name for r in roi.rings]

    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    g0 = None
    while idx < int(round(82.0 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        tracker.update(frame)
        if t < START_T:
            idx += 1
            continue
        rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        if g0 is None:
            g0 = float(np.percentile(v, 90))
        g = float(np.clip(float(np.percentile(v, 90)) / max(1.0, g0), 0.6, 1.6))

        for i, (x, y, w, h) in enumerate(rects):
            cur = v[y:y + h, x:x + w].copy()
            if bases[i] is None:
                if prev[i] is not None and prev[i].shape == cur.shape:
                    mot = float((cv2.absdiff(cur, prev[i]) > 12).mean())
                    if mot < MOTION_THR:
                        bufs[i].append(cur.copy())
                prev[i] = cur
                if len(bufs[i]) >= BASE_N:
                    bases[i] = np.median(np.stack(list(bufs[i]), axis=0), axis=0).astype(np.uint8)
                    print(f"[{t:6.2f}s] base {labels[i]} "
                          f"(样本 {len(bufs[i])})")
                continue
            b = bases[i]
            bm = float(np.median(b))
            cm = float(np.median(cur))
            rel = (cm / max(1.0, bm)) / max(1e-3, g)
            vn = cur.astype(np.float32) / max(1e-3, g)
            diff = float((np.abs(vn - b.astype(np.float32)) > diff_thr).mean())
            dark = (float((vn < 0.7 * bm).mean()) - float((b < 0.7 * bm).mean()))
            is_occ = (rel < rel_gain or diff > diff_frac or dark > dark_delta)
            if is_occ:
                occ[i] += 1
            else:
                occ[i] = max(0, occ[i] - 1)
            if occ[i] >= confirm and not visited[i]:
                visited[i] = True
                print(f"[{t:6.2f}s] +{labels[i]:5s} rel={rel:.2f} "
                      f"diff={diff:.2f} dark={dark:.2f} g={g:.2f}")
        idx += 1
    cap.release()
    print("final", sum(visited), "/", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

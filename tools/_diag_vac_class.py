"""原型 v6：不定位工具，直接对环框内的“变化像素”做颜色分类。

- 基线取 63~68s（画线结束、吸尘器未压板）的逐环中值；
- 变化像素按当前帧颜色分类：亮=手套、饱和黄=笔/FPC、灰/暗=吸尘器管身、阴影；
- 只在“变化面积够大 且 灰/暗占主导”时记该环。
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

OUT = os.path.join(ROOT, "out", "_vac_diag")
BASE_TS = list(np.arange(63.0, 68.0, 0.5))
TEST_TS = list(np.arange(50.0, 88.5, 0.25))


def ring_patches(rect, rings):
    out = []
    for r in rings:
        x, y, w, h = r.rect_in(roi.H_board)
        out.append(rect[y:y + h, x:x + w])
    return out


def classify(cur_bgr, d_mask):
    hsv = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    sel = d_mask > 0
    n = int(sel.sum())
    if n == 0:
        return dict(n=0)
    hh, ss, vv = h[sel], s[sel], v[sel]
    bright = float((vv >= 200).mean())
    yellow = float(((hh >= 18) & (hh <= 40) & (ss >= 120)).mean())
    grey = float(((ss <= 75) & (vv >= 70) & (vv < 200)).mean())
    dark = float((vv < 70).mean())
    return dict(n=n, bright=bright, yellow=yellow, grey=grey, dark=dark)


def main() -> int:
    global roi
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    base_acc = [[] for _ in range(len(roi.rings))]
    base_ready = False
    wanted_base = {int(round(t * fps)) for t in BASE_TS}
    wanted_test = {int(round(t * fps)): t for t in TEST_TS}
    visited = [False] * len(roi.rings)
    first = {}
    while idx < int(round(88.5 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in wanted_base:
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            for i, p in enumerate(ring_patches(rect, roi.rings)):
                base_acc[i].append(p.astype(np.float32))
        if idx in wanted_test:
            t = wanted_test[idx]
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            if not base_ready and len(base_acc[0]) >= 5:
                base = [np.median(np.stack(a, axis=0), axis=0) for a in base_acc]
                base_ready = True
                print("baseline ready", len(base_acc[0]))
            if base_ready:
                for i, (r, p) in enumerate(zip(roi.rings, ring_patches(rect, roi.rings))):
                    b = base[i]
                    d = np.max(np.abs(p.astype(np.float32) - b), axis=2)
                    dm = (d > 30).astype(np.uint8)
                    frac = float(dm.mean())
                    info = classify(p, dm)
                    vac = info.get("grey", 0.0) + info.get("dark", 0.0)
                    if (not visited[i] and frac > 0.30 and vac > 0.55
                            and info.get("bright", 0.0) < 0.40
                            and info.get("yellow", 0.0) < 0.30):
                        visited[i] = True
                        first[r.name] = t
                        print(f"[{t:6.2f}s] +{r.name} frac={frac:.2f} "
                              f"grey={info['grey']:.2f} dark={info['dark']:.2f} "
                              f"bright={info['bright']:.2f} yellow={info['yellow']:.2f}")
                if abs(t - round(t)) < 1e-6 and int(round(t)) % 2 == 0:
                    print(f"[{t:6.2f}s] visited {sum(visited)}/{len(visited)}")
        idx += 1
    cap.release()
    print("final", sum(visited), "/", len(visited))
    print("first", sorted(first.items(), key=lambda kv: kv[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

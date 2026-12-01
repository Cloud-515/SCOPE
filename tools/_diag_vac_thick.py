"""原型 v10：环框内“中性灰 + 有厚度 + 比基线更暗”的遮挡物才算吸尘器。

- 灰管：S<=45, 90<=V<=205, 距离变换厚度>=4px；
- 手套/袖套 S 40~90，不算中性灰；
- 画线笔细，厚度不够；
- 手离开后露出的环更亮，不满足“更暗”，不会误点亮。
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

BASE_T0, BASE_T1 = 62.0, 68.0
TEST_T0, TEST_T1 = 46.0, 88.0
CONFIRM = 3


def main() -> int:
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    rects = []
    for r in roi.rings:
        x, y, w, h = r.rect_in(roi.H_board)
        rects.append((x, y, w, h))
    labels = [r.name for r in roi.rings]
    n = len(rects)
    acc = [[] for _ in range(n)]
    edge_acc = [[] for _ in range(n)]
    edge_base = [0.0] * n
    base = [None] * n
    occ = [0] * n
    visited = [False] * n
    first = {}

    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    prev_rect = None
    while idx < int(round(TEST_T1 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        tracker.update(frame)
        if t < BASE_T0:
            idx += 1
            continue
        rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        hh = hsv[:, :, 0]
        bgr = rect
        hand_m = (((hh >= 15) & (hh <= 40) & (s >= 30) & (s <= 110)
                   & (v >= 150)) |
                  ((hh >= 95) & (hh <= 145) & (s >= 25) & (s <= 110)
                   & (v >= 140))).astype(np.uint8) * 255
        hand_m = cv2.dilate(hand_m, np.ones((51, 51), np.uint8))
        if t < BASE_T1:
            for i, (x, y, w, h) in enumerate(rects):
                acc[i].append(bgr[y:y + h, x:x + w].astype(np.float32))
                pg = cv2.cvtColor(bgr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
                pg = cv2.createCLAHE(2.0, (4, 4)).apply(pg)
                edge_acc[i].append(float((cv2.Canny(pg, 30, 90) > 0).mean()))
        else:
            if base[0] is None:
                for i in range(n):
                    base[i] = np.median(np.stack(acc[i], axis=0), axis=0)
                    edge_base[i] = float(np.median(edge_acc[i]))
                print("baseline frames", len(acc[0]))
            for i, (x, y, w, h) in enumerate(rects):
                cur = bgr[y:y + h, x:x + w]
                b = base[i]
                d = np.max(np.abs(cur.astype(np.float32) - b), axis=2)
                neutral = ((s[y:y + h, x:x + w] <= 45) &
                           (v[y:y + h, x:x + w] >= 90) &
                           (v[y:y + h, x:x + w] <= 205))
                cand = ((d > 25) & neutral).astype(np.uint8)
                if cand.sum() < 80:
                    occ[i] = max(0, occ[i] - 1)
                    continue
                cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN,
                                        np.ones((3, 3), np.uint8))
                dist = cv2.distanceTransform(cand, cv2.DIST_L2, 3)
                thick = float(dist.max())
                area = int(cand.sum())
                bm = float(np.median(b))
                cm = float(np.median(cur))
                darken = cm < bm * 0.98
                pg = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
                pg = cv2.createCLAHE(2.0, (4, 4)).apply(pg)
                edge_now = float((cv2.Canny(pg, 30, 90) > 0).mean())
                texture_drop = edge_now < edge_base[i] * 0.65
                if area >= 120 and thick >= 4.0 and darken:
                    cy, cx = y + h / 2.0, x + w / 2.0
                    if hand_m[int(np.clip(cy, 0, hand_m.shape[0] - 1)),
                              int(np.clip(cx, 0, hand_m.shape[1] - 1))] > 0:
                        occ[i] = 0
                        continue
                    occ[i] += 1
                else:
                    occ[i] = max(0, occ[i] - 1)
                if occ[i] >= CONFIRM and not visited[i]:
                    visited[i] = True
                    first[labels[i]] = t
                    print(f"[{t:6.2f}s] +{labels[i]:5s} area={area} "
                          f"thick={thick:.1f} cm={cm:.0f} bm={bm:.0f} edge={edge_now:.2f}/{edge_base[i]:.2f}")
            if abs(t - round(t)) < 1e-6 and int(round(t)) % 2 == 0:
                print(f"[{t:6.2f}s] {sum(visited)}/{n}")
        idx += 1
    cap.release()
    print("final", sum(visited), "/", n)
    print("first", sorted(first.items(), key=lambda kv: kv[1]))
    print("by81", sum(1 for v in first.values() if v <= 81.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

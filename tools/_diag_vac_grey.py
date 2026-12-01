"""原型 v9：环框内“中性灰覆盖率”上升 = 吸尘器管身压过。

- 手套/袖套是暖白/浅蓝（S 40~90），不算灰；
- 画线笔细（覆盖面积小）；
- 吸尘器灰管 S~28、V~176，覆盖环框时灰色占比明显上升。
用每环自己的灰色占比基线（中值）做相对判据，不用整幅差分。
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
WATCH = ["R0C0", "R0C12", "R1C6", "R2C6", "R3C6", "R3C0"]


def grey_fracs(rect, rects):
    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    grey = ((s <= 45) & (v >= 100) & (v <= 205))
    out = []
    for x, y, w, h in rects:
        out.append(float(grey[y:y + h, x:x + w].mean()))
    return out


def main() -> int:
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    rects = []
    for r in roi.rings:
        x, y, w, h = r.rect_in(roi.H_board)
        rects.append((x, y, w, h))
    labels = [r.name for r in roi.rings]
    watch_idx = [labels.index(n) for n in WATCH if n in labels]
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    series = {}
    t_list = []
    while idx < int(round(88.5 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        tracker.update(frame)
        if idx % 15 == 0:                 # 0.5s
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            gf = grey_fracs(rect, rects)
            t_list.append(t)
            for i, name in enumerate(labels):
                series.setdefault(name, []).append(gf[i])
        idx += 1
    cap.release()
    t_arr = np.array(t_list)
    print("t," + ",".join(WATCH))
    for k, t in enumerate(t_arr):
        if abs(t - round(t)) < 1e-6 and 46 <= t <= 88:
            print(f"{t:.1f}," + ",".join(f"{series[n][k]:.2f}" for n in WATCH))
    # 用 60~68s 中值作基线，找每环首次上升
    base_mask = (t_arr >= 60) & (t_arr <= 68)
    first = {}
    for name in labels:
        arr = np.array(series[name])
        base = float(np.median(arr[base_mask])) if base_mask.any() else 0.0
        # 连续 3 个 0.5s 采样 > base+0.20
        hits = arr > base + 0.20
        run = 0
        for k, h in enumerate(hits):
            run = run + 1 if h else 0
            if run >= 3 and name not in first:
                first[name] = float(t_arr[k - 2])
    print("first marks:", sorted(first.items(), key=lambda kv: kv[1]))
    print("count by 81:", sum(1 for v in first.values() if v <= 81.0),
          " count total:", len(first))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

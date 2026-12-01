"""吸嘴/画线笔局部颜色采样：查看 70.2s 吸嘴与 54s 画笔的 HSV 差异。"""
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


def sample(name, bgr, x0, y0, x1, y1):
    crop = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    flat = hsv.reshape(-1, 3)
    print(f"--- {name} rect=({x0},{y0},{x1},{y1}) n={len(flat)}")
    for ch, label in enumerate("HSV"):
        q = np.percentile(flat[:, ch], [10, 25, 50, 75, 90])
        print(f"  {label}: p10={q[0]:.0f} p25={q[1]:.0f} p50={q[2]:.0f} "
              f"p75={q[3]:.0f} p90={q[4]:.0f}")
    z = cv2.resize(crop, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(OUT, f"sample_{name}.png"), z)


def main() -> int:
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    targets = {int(round(70.2 * fps)): "nozzle_70", int(round(54.0 * fps)): "pen_54"}
    while idx <= max(targets):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in targets:
            refv = tracker.warp_to_reference(frame)
            cv2.imwrite(os.path.join(OUT, f"ref_{targets[idx]}.png"), refv)
            if targets[idx] == "nozzle_70":
                sample("nozzle_tip", refv, 770, 120, 830, 180)
                sample("nozzle_collar", refv, 750, 90, 820, 140)
                sample("nozzle_hand", refv, 700, 40, 780, 100)
            else:
                sample("pen_54", refv, 420, 90, 560, 200)
        idx += 1
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

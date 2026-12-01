"""原型 v4：用「参考帧里不存在的粗黑软管」作为吸尘器在场门控。

- 吸尘器软管是本场景唯一“粗黑、可移动、且标定参考帧里没有”的结构；
- 固定黑色导轨/电池黑条在参考帧里存在，做静态暗掩膜剔除；
- 画线笔太细、手套太亮，都过不了厚度/灰度门。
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
TS = list(np.arange(46, 88.5, 0.5))


def dark_mask(bgr):
    v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    m = (v < 88).astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def hose_foreground(ref_bgr, ref_dark_keep, min_area=1200):
    dark = dark_mask(ref_bgr)
    fore = cv2.bitwise_and(dark, cv2.bitwise_not(ref_dark_keep))
    fore = cv2.morphologyEx(fore, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    fore = cv2.morphologyEx(fore, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(fore, 8)
    best = None
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w, hh = int(stats[i, 2]), int(stats[i, 3])
        if area < min_area or min(w, hh) < 18 or max(w, hh) < 80:
            continue
        if max(w, hh) < 1.5 * max(1, min(w, hh)):
            continue
        if best is None or area > best["area"]:
            best = dict(area=area, box=(int(stats[i, 0]), int(stats[i, 1]), w, hh),
                        c=(float(cent[i][0]), float(cent[i][1])))
    return best, dark, fore


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    ref_view = tracker.warp_to_reference(ref)
    ref_dark_keep = cv2.dilate(dark_mask(ref_view), np.ones((15, 15), np.uint8))
    print("ref_dark_keep ratio", float((ref_dark_keep > 0).mean()))

    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    wanted = {int(round(t * fps)): t for t in TS}
    saved = 0
    while idx < int(round(88.5 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in wanted:
            t = wanted[idx]
            refv = tracker.warp_to_reference(frame)
            best, dark, fore = hose_foreground(refv, ref_dark_keep)
            print(f"[{t:5.1f}s] hose={best is not None} "
                  f"area={None if best is None else best['area']} "
                  f"box={None if best is None else best['box']}")
            if saved < 16 and t in (50, 54, 58, 62, 64, 66, 68, 69, 70, 71,
                                    72, 74, 76, 78, 80, 81):
                im = refv.copy()
                if best is not None:
                    x, y, w, hh = best["box"]
                    cv2.rectangle(im, (x, y), (x + w, y + hh), (0, 255, 0), 3)
                cv2.putText(im, f"{t:g}s hose={best is not None}", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
                cv2.imwrite(os.path.join(OUT, f"hose_{t:g}.jpg"), im,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                cv2.imwrite(os.path.join(OUT, f"hosefore_{t:g}.png"), fore)
                saved += 1
        idx += 1
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

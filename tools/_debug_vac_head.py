#!/usr/bin/env python
"""调试吸尘头灰嘴分割（开发用）。"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.vacuum_head import VacuumHeadDetector, _dist_point_box  # noqa: E402


def main() -> None:
    t = float(sys.argv[1]) if len(sys.argv) > 1 else 72.0
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("取帧失败")
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    det = VacuumHeadDetector()
    hands = det._hand_blobs(frame, hsv)
    bands = det._yellow_bands(hsv)
    print(f"t={t} hands={len(hands)} bands={len(bands)}")
    for bi, band in enumerate(bands[:4]):
        hand = None
        for hx, hy, ha in hands:
            if hy > band["cy"] + det.p["hand_below_margin"]:
                continue
            d = float(np.hypot(band["cx"] - hx, band["cy"] - hy))
            if d > det.p["hand_gate_px"] or d < det.p["hand_min_dist_px"]:
                continue
            if (band["x"] - 5 <= hx <= band["x"] + band["w"] + 5 and
                    band["y"] - 5 <= hy <= band["y"] + band["h"] + 5):
                continue
            hand = (hx, hy, d)
            break
        print(f" band#{bi} {band} hand={hand}")
        if hand is None:
            continue
        tube = det._tube(hsv, band)
        if tube is None:
            print("  no tube")
            continue
        print(f"  tube={tube}")
        hd = det._head(hsv, band, tube)
        print(f"  _head -> {hd}")
        tipx, tipy = tube["tip"]
        W, H = hsv.shape[1], hsv.shape[0]
        sw, sh = int(det.p["head_search_w"]), int(det.p["head_search_h"])
        x0, x1 = max(0, int(tipx - sw)), min(W, int(tipx + sw))
        y0, y1 = max(0, int(tipy - 0.35 * sh)), min(H, int(tipy + sh))
        roi = hsv[y0:y1, x0:x1]
        s, v = roi[:, :, 1], roi[:, :, 2]
        grey = ((s <= int(det.p["head_grey_s_max"])) &
                (v >= int(det.p["head_grey_v_lo"])) &
                (v <= int(det.p["head_grey_v_hi"]))).astype(np.uint8) * 255
        dark = ((v <= int(det.p["head_dark_v"])) &
                (s <= int(det.p["head_dark_s"]))).astype(np.uint8) * 255
        for name, mask in (("grey", grey), ("dark", dark)):
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                    np.ones((3, 3), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                    np.ones((3, 3), np.uint8))
            n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
            print(f"  {name}: roi=({x0},{y0},{x1},{y1}) components={n - 1}")
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                x = int(stats[i, cv2.CC_STAT_LEFT]) + x0
                y = int(stats[i, cv2.CC_STAT_TOP]) + y0
                w = int(stats[i, cv2.CC_STAT_WIDTH])
                h = int(stats[i, cv2.CC_STAT_HEIGHT])
                d = _dist_point_box(tipx, tipy, (x, y, w, h))
                cx = x + w / 2.0
                checks = {
                    "area": int(det.p["head_area_min"]) <= area <= int(det.p["head_area_max"]),
                    "wh": max(w, h) <= int(det.p["head_max_wh"]),
                    "min3": min(w, h) >= 3,
                    "aspect": min(w, h) / max(1.0, max(w, h)) >= float(det.p["head_aspect_min"]),
                    "gate": d <= float(det.p["head_gate_px"]),
                    "y_top": y <= tipy + float(det.p["head_gate_px"]),
                    "y_bot": y + h >= tipy - 6,
                    "cx": abs(cx - tipx) <= max(1.5 * band["w"], 0.75 * w),
                }
                print(f"    i={i} area={area} box=({x},{y},{w},{h}) "
                      f"d={d:.1f} cx={cx:.1f} tipx={tipx:.1f} "
                      f"checks={checks}")
        # save masks for viewing
        ok, buf = cv2.imencode(".png", grey)
        if ok:
            buf.tofile(os.path.join(ROOT, "out", f"head_grey_{t:.0f}.png"))
        ok, buf = cv2.imencode(".png", dark)
        if ok:
            buf.tofile(os.path.join(ROOT, "out", f"head_dark_{t:.0f}.png"))
        crop = frame[max(0, int(tipy - 60)):min(H, int(tipy + 120)),
                     max(0, int(tipx - 130)):min(W, int(tipx + 130))]
        crop = cv2.resize(crop, None, fx=3, fy=3,
                          interpolation=cv2.INTER_NEAREST)
        ok, buf = cv2.imencode(".jpg", crop)
        if ok:
            buf.tofile(os.path.join(ROOT, "out", f"head_zoom_{t:.0f}.jpg"))


if __name__ == "__main__":
    main()

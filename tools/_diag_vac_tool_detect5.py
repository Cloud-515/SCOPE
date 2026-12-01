"""原型 v5：手套锚点 + 黄色胶带握把 + 灰色粗管 = 吸尘器。

画线笔是细黑笔、没有黄色握把；黄色 FPC 是横向长条，用长宽比排除。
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
from scope.targets import HandTarget  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

OUT = os.path.join(ROOT, "out", "_vac_diag")
TS = list(np.arange(46, 88.5, 0.5))


def _comps(mask, min_area):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_area:
            out.append((i, area, stats[i], cent[i]))
    return lab, out


def detect_tool(ref_bgr, hands):
    if not hands:
        return None
    hsv = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    yellow = ((h >= 18) & (h <= 40) & (s >= 120) & (v >= 110)).astype(np.uint8) * 255
    grey = ((s <= 60) & (v >= 80) & (v <= 205)).astype(np.uint8) * 255
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    grey = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    ly, ycomps = _comps(yellow, 150)
    lg, gcomps = _comps(grey, 300)
    best = None
    H, W = ref_bgr.shape[:2]
    for hp in hands:
        hx, hy = float(hp[0]), float(hp[1])
        x0, x1 = int(max(0, hx - 220)), int(min(W, hx + 220))
        y0, y1 = int(max(0, hy - 60)), int(min(H, hy + 320))
        if x1 <= x0 or y1 <= y0:
            continue
        for yi, yarea, yst, yct in ycomps:
            yw, yh = int(yst[2]), int(yst[3])
            cx, cy = float(yct[0]), float(yct[1])
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                continue
            if yarea > 5000 or yw > 90 or yh > 100:
                continue
            if yw > 1.8 * max(1, yh):
                continue                       # 横向 FPC/胶带卷
            d_hand = float(np.hypot(cx - hx, cy - hy))
            if d_hand > 180:
                continue
            for gi, garea, gst, gct in gcomps:
                gw, gh = int(gst[2]), int(gst[3])
                if garea > 40000 or max(gw, gh) < 60 or min(gw, gh) < 12:
                    continue
                if max(gw, gh) < 1.8 * max(1, min(gw, gh)):
                    continue
                dx = max(gst[0] - cx, 0, cx - (gst[0] + gw))
                dy = max(gst[1] - cy, 0, cy - (gst[1] + gh))
                if float(np.hypot(dx, dy)) > 35:
                    continue
                sub = lg[gst[1]:gst[1] + gh, gst[0]:gst[0] + gw] == gi
                ys, xs = np.nonzero(sub)
                if len(xs) < 200:
                    continue
                y_max = int(ys.max())
                band = max(2, int(0.06 * (y_max - ys.min() + 1)))
                sel = ys >= y_max - band
                tip = (float(np.median(xs[sel])) + gst[0], float(y_max) + gst[1])
                # 工具必须从握把向下延伸（tip 在握把下方）
                if tip[1] < cy - 10:
                    continue
                score = garea / (1.0 + d_hand)
                if best is None or score > best["score"]:
                    best = dict(score=score, tip=tip, hand=(hx, hy),
                                grip=(cx, cy), yarea=yarea, garea=garea,
                                grey_box=(int(gst[0]), int(gst[1]), gw, gh))
    return best


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    board = (roi.board_quad * 0.5).astype(np.float32)
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    hand = HandTarget({"half_res": 0})
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    wanted = {int(round(t * fps)): t for t in TS}
    saved = 0
    inside_times = []
    while idx < int(round(88.5 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in wanted:
            t = wanted[idx]
            refv = tracker.warp_to_reference(frame)
            hsv = cv2.cvtColor(refv, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(refv, cv2.COLOR_BGR2GRAY)
            hands = hand.update(refv, hsv, gray, t)
            best = detect_tool(refv, hands)
            inside = None
            if best is not None:
                inside = cv2.pointPolygonTest(board, best["tip"], False) >= 0
                if inside:
                    inside_times.append(t)
            print(f"[{t:5.1f}s] hands={len(hands)} tool={best is not None} "
                  f"tip={None if best is None else tuple(round(v) for v in best['tip'])} "
                  f"in_board={inside}")
            if saved < 18 and t in (50, 52, 54, 56, 58, 60, 62, 64, 66, 68, 69,
                                    70, 70.5, 71, 72, 74, 78, 80):
                im = refv.copy()
                cv2.polylines(im, [np.int32(np.round(board))], True, (255, 200, 0), 2)
                for hp in hands:
                    cv2.drawMarker(im, (int(hp[0]), int(hp[1])), (255, 0, 255),
                                   cv2.MARKER_TILTED_CROSS, 26, 2)
                if best is not None:
                    p = (int(round(best["tip"][0])), int(round(best["tip"][1])))
                    cv2.drawMarker(im, p, (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
                    x, y, w, hh = best["grey_box"]
                    cv2.rectangle(im, (x, y), (x + w, y + hh), (0, 255, 0), 2)
                cv2.putText(im, f"{t:g}s in={inside}", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
                cv2.imwrite(os.path.join(OUT, f"tool5_{t:g}.jpg"), im,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                saved += 1
        idx += 1
    cap.release()
    print("inside times", inside_times)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

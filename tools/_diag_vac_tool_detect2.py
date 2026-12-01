"""原型 v2：黄色胶带套环 + 灰色粗吸管 = 吸尘器；细黑笔/手套不满足。

输出每个采样时刻：是否检到吸尘器、吸嘴尖、是否在工件平面内。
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


def _comps(mask, min_area):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        out.append((i, area, stats[i], cent[i]))
    return lab, out


def detect_tool(ref_bgr):
    hsv = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    yellow = ((h >= 18) & (h <= 40) & (s >= 120) & (v >= 110)).astype(np.uint8) * 255
    grey = ((s <= 55) & (v >= 85) & (v <= 205)).astype(np.uint8) * 255
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    grey = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    ly, ycomps = _comps(yellow, 200)
    lg, gcomps = _comps(grey, 300)

    best = None
    for yi, yarea, yst, yct in ycomps:
        yw, yh = int(yst[2]), int(yst[3])
        if yarea > 5000 or yw > 90 or yh > 110:
            continue
        if yw > 1.6 * max(1, yh):
            continue                       # 横向长条：FPC / 工装
        for gi, garea, gst, gct in gcomps:
            gw, gh = int(gst[2]), int(gst[3])
            if garea > 30000 or max(gw, gh) < 55 or min(gw, gh) < 10:
                continue
            if max(gw, gh) < 1.6 * max(1, min(gw, gh)):
                continue
            dx = max(gst[0] - yct[0], 0, yct[0] - (gst[0] + gw))
            dy = max(gst[1] - yct[1], 0, yct[1] - (gst[1] + gh))
            dist = float(np.hypot(dx, dy))
            if dist > 30:
                continue
            # 套环必须位于灰色管的一侧（不是浮在别的灰块上）
            sub = lg[gst[1]:gst[1] + gh, gst[0]:gst[0] + gw] == gi
            ys, xs = np.nonzero(sub)
            if len(xs) < 200:
                continue
            # 吸嘴尖：灰色管最下方的水平带
            y_max = int(ys.max())
            band = max(2, int(0.06 * (y_max - ys.min() + 1)))
            sel = ys >= y_max - band
            tip = (float(np.median(xs[sel])) + gst[0], float(y_max) + gst[1])
            score = float(garea) / (1.0 + dist)
            if best is None or score > best["score"]:
                best = dict(score=score, tip=tip,
                            collar=(float(yct[0]), float(yct[1])),
                            yarea=yarea, garea=garea, dist=dist,
                            grey_box=(int(gst[0]), int(gst[1]), gw, gh),
                            ybox=(int(yst[0]), int(yst[1]), yw, yh))
    return best


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    board = (roi.board_quad * 0.5).astype(np.float32)   # ref view 是半分辨率
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    wanted = {int(round(t * fps)): t for t in TS}
    saved = 0
    first_in = None
    while idx < int(round(88.5 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in wanted:
            t = wanted[idx]
            refv = tracker.warp_to_reference(frame)
            best = detect_tool(refv)
            inside = None
            if best is not None:
                inside = cv2.pointPolygonTest(board, best["tip"], False) >= 0
                if inside and first_in is None:
                    first_in = t
            print(f"[{t:5.1f}s] tool={best is not None} "
                  f"tip={None if best is None else tuple(round(v) for v in best['tip'])} "
                  f"in_board={inside}")
            if saved < 16 and t in (50, 52, 54, 56, 58, 60, 64, 66, 68, 69, 70,
                                    70.5, 71, 72, 74, 78):
                im = refv.copy()
                cv2.polylines(im, [np.int32(np.round(board))], True, (255, 200, 0), 2)
                if best is not None:
                    p = (int(round(best["tip"][0])), int(round(best["tip"][1])))
                    cv2.drawMarker(im, p, (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
                    cv2.circle(im, p, 24, (0, 0, 255), 2)
                    cv2.rectangle(im, (best["grey_box"][0], best["grey_box"][1]),
                                  (best["grey_box"][0] + best["grey_box"][2],
                                   best["grey_box"][1] + best["grey_box"][3]),
                                  (0, 255, 0), 2)
                cv2.putText(im, f"{t:g}s in={inside}", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
                cv2.imwrite(os.path.join(OUT, f"tool2_{t:g}.jpg"), im,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                saved += 1
        idx += 1
    cap.release()
    print("first_in_board", first_in)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

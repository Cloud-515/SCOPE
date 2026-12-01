"""原型：用「黄色套环 + 灰色吸管 + 黑色软管」识别吸尘器，避免把画线笔/手套当吸尘。

输出每个采样时刻的检测结果与吸嘴尖是否位于工件平面内。
只用于验证可行性，不接入生产代码。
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
TS = list(np.arange(46, 88.5, 1.0))


def _components(mask, min_area):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        out.append((i, area, stats[i], cent[i]))
    return n, lab, stats, cent, out


def detect_tool(ref_bgr):
    hsv = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    yellow = ((h >= 20) & (h <= 40) & (s >= 90) & (v >= 100)).astype(np.uint8) * 255
    grey = ((s < 65) & (v >= 70) & (v <= 215)).astype(np.uint8) * 255
    dark = (v < 85).astype(np.uint8) * 255
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    grey = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    ny, ly, sy, cy, ycomps = _components(yellow, 150)
    ng, lg, sg, cg, gcomps = _components(grey, 200)
    nd, ld, sd, cd, dcomps = _components(dark, 1500)

    # 黑色软管候选：粗、长、面积大
    hose = None
    for i, area, st, ct in dcomps:
        w, hh = int(st[2]), int(st[3])
        if area > 150000 or max(w, hh) < 80:
            continue
        if min(w, hh) < 18:
            continue
        if hose is None or area > hose[1]:
            hose = (ct, area, (w, hh))

    best = None
    for yi, yarea, yst, yct in ycomps:
        yw, yh = int(yst[2]), int(yst[3])
        if yarea > 6000 or yw > 130 or yh > 130:
            continue                       # 大块黄色工装/料盒
        if max(yw, yh) > 3.2 * max(1, min(yw, yh)):
            continue                       # 长条 FPC / 笔身
        # 找贴套环的灰色细长件
        for gi, garea, gst, gct in gcomps:
            gw, gh = int(gst[2]), int(gst[3])
            if garea > 40000 or max(gw, gh) < 45:
                continue
            # 距离：灰色件 bbox 到套环中心
            dx = max(gst[0] - yct[0], 0, yct[0] - (gst[0] + gw))
            dy = max(gst[1] - yct[1], 0, yct[1] - (gst[1] + gh))
            dist = float(np.hypot(dx, dy))
            if dist > 90:
                continue
            sub = (lg == gi)
            ys, xs = np.nonzero(sub)
            if len(xs) < 100:
                continue
            elong = float(max(gw, gh) / max(1, min(gw, gh)))
            if elong < 1.4:
                continue
            # 吸嘴尖：灰色件最下方的点（参考视图里工具朝下）
            tip = (float(np.median(xs[ys >= ys.max() - 6])), float(ys.max()))
            score = garea / (1.0 + dist)
            if best is None or score > best["score"]:
                best = dict(score=score, tip=tip, collar=(float(yct[0]), float(yct[1])),
                            collar_area=yarea, grey_area=garea, dist=dist, elong=elong,
                            grey_box=(int(gst[0]), int(gst[1]), gw, gh))
    hose_d = None
    if hose is not None and best is not None:
        hose_d = float(np.hypot(hose[0][0] - best["tip"][0],
                                hose[0][1] - best["tip"][1]))
    return best, hose, hose_d


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    board = roi.board_quad.astype(np.float32)
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    assert ok
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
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
            best, hose, hose_d = detect_tool(refv)
            inside = None
            if best is not None:
                inside = cv2.pointPolygonTest(board, best["tip"], False) >= 0
            print(f"[{t:5.1f}s] tool={best is not None} "
                  f"tip={None if best is None else tuple(round(v) for v in best['tip'])} "
                  f"in_board={inside} "
                  f"collar={None if best is None else round(best['collar_area'])} "
                  f"grey={None if best is None else round(best['grey_area'])} "
                  f"hose={None if hose is None else hose[2]} "
                  f"d_hose={None if hose_d is None else round(hose_d)}")
            if saved < 12 and t in (50, 54, 58, 62, 64, 66, 68, 69, 70, 71, 72, 74):
                im = refv.copy()
                cv2.polylines(im, [np.int32(np.round(board))], True, (255, 200, 0), 2)
                if best is not None:
                    p = (int(round(best["tip"][0])), int(round(best["tip"][1])))
                    cv2.drawMarker(im, p, (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
                    cv2.circle(im, p, 40, (0, 0, 255), 2)
                    cv2.putText(im, f"{t:g}s", (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                                1.4, (0, 255, 255), 3)
                cv2.imwrite(os.path.join(OUT, f"tool_{int(t):02d}.jpg"), im,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                saved += 1
        idx += 1
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

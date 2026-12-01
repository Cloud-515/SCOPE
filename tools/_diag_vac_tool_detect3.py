"""原型 v3：稳像参考视图里用「帧间运动 + 粗中性色/暗色」定位吸尘器管身与吸嘴尖。

思路：
- 工件在参考视图里是静止的；画线笔细（~5px），手套亮（V>210），都能被形态学剔除。
- 吸尘器灰管（S<70, V 80~205）和黑软管（V<90）都粗（>=15px），运动时保留。
- 取最大粗运动块的“最低点”作为吸嘴尖；尖在工件四边形内才算接触。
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


def detect(ref_bgr, prev_gray, min_thick=9):
    gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if prev_gray is None:
        return None, gray
    motion = (cv2.absdiff(gray, prev_gray) > 16).astype(np.uint8) * 255
    neutral = (((s <= 70) & (v >= 75) & (v <= 210)) |
               (v < 90)).astype(np.uint8) * 255
    mask = cv2.bitwise_and(motion, neutral)
    # 只保留“厚”结构：开运算核 >= min_thick，细笔/反光条纹被剔除
    k = np.ones((min_thick, min_thick), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w, hh = int(stats[i, 2]), int(stats[i, 3])
        if area < 250 or hh < 35 or w < 10:
            continue
        if area > 60000:
            continue
        comp = lab[stats[i, 1]:stats[i, 1] + hh, stats[i, 0]:stats[i, 0] + w] == i
        ys, xs = np.nonzero(comp)
        y_max = int(ys.max())
        band = max(2, int(0.05 * hh))
        sel = ys >= y_max - band
        tip = (float(np.median(xs[sel])) + int(stats[i, 0]), float(y_max) + int(stats[i, 1]))
        score = area
        if best is None or score > best["score"]:
            best = dict(score=score, tip=tip, area=area,
                        box=(int(stats[i, 0]), int(stats[i, 1]), w, hh))
    return best, gray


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
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    wanted = {int(round(t * fps)): t for t in TS}
    prev_gray = None
    saved = 0
    first_in = None
    inside_times = []
    while idx < int(round(88.5 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in wanted:
            t = wanted[idx]
            refv = tracker.warp_to_reference(frame)
            best, gray = detect(refv, prev_gray)
            inside = None
            if best is not None:
                inside = cv2.pointPolygonTest(board, best["tip"], False) >= 0
                if inside:
                    inside_times.append(t)
                    if first_in is None:
                        first_in = t
            print(f"[{t:5.1f}s] tool={best is not None} "
                  f"tip={None if best is None else tuple(round(v) for v in best['tip'])} "
                  f"in_board={inside} area={None if best is None else best['area']}")
            if saved < 18 and t in (50, 52, 54, 56, 58, 60, 62, 64, 66, 68, 69,
                                    70, 70.5, 71, 72, 74, 78, 80):
                im = refv.copy()
                cv2.polylines(im, [np.int32(np.round(board))], True, (255, 200, 0), 2)
                if best is not None:
                    p = (int(round(best["tip"][0])), int(round(best["tip"][1])))
                    cv2.drawMarker(im, p, (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
                    x, y, w, hh = best["box"]
                    cv2.rectangle(im, (x, y), (x + w, y + hh), (0, 255, 0), 2)
                cv2.putText(im, f"{t:g}s in={inside}", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
                cv2.imwrite(os.path.join(OUT, f"tool3_{t:g}.jpg"), im,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                saved += 1
            prev_gray = gray
        else:
            # 保证 prev 是上一帧（按处理帧步长 1s 时，运动差分会跨 1s，仍然可用；
            # 正式实现会逐帧更新）
            refv = tracker.warp_to_reference(frame)
            prev_gray = cv2.cvtColor(refv, cv2.COLOR_BGR2GRAY)
        idx += 1
    cap.release()
    print("first_in_board", first_in)
    print("inside times", inside_times[:40], "...", inside_times[-10:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""原型 v8：只检测“在动的粗黑软管”作为吸尘器在场门控。

软管是本场景唯一面积大、粗、黑且会移动的结构；固定导轨/电池黑条不动，
细画线笔厚度不够，手套/蓝袖套是亮色。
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
from scope.tracking import SceneTracker  # noqa: E402

OUT = os.path.join(ROOT, "out", "_vac_diag")
TS = list(np.arange(50, 88.5, 0.25))


def dark_blobs(bgr):
    v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    m = (v < 90).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w, h = int(stats[i, 2]), int(stats[i, 3])
        if area < 1200 or min(w, h) < 18 or max(w, h) < 70:
            continue
        if max(w, h) < 1.4 * max(1, min(w, h)):
            continue
        comp = (lab == i)
        out.append(dict(area=area, box=(int(stats[i, 0]), int(stats[i, 1]), w, h),
                        c=(float(cent[i][0]), float(cent[i][1])), mask=comp))
    out.sort(key=lambda d: -d["area"])
    return out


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
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    wanted = {int(round(t * fps)): t for t in TS}
    prev = []          # 上一帧候选
    saved = 0
    while idx < int(round(88.5 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in wanted:
            t = wanted[idx]
            refv = tracker.warp_to_reference(frame)
            blobs = dark_blobs(refv)
            # 与上一帧候选做匹配，计算变化
            for b in blobs:
                best_iou = 0.0
                best_d = 1e9
                for pb in prev:
                    inter = np.logical_and(b["mask"], pb["mask"]).sum()
                    union = np.logical_or(b["mask"], pb["mask"]).sum()
                    iou = float(inter / max(1, union))
                    d = float(np.hypot(b["c"][0] - pb["c"][0],
                                       b["c"][1] - pb["c"][1]))
                    if iou > best_iou:
                        best_iou = iou
                    best_d = min(best_d, d)
                b["iou"] = best_iou
                b["move"] = best_d
            if blobs:
                b = blobs[0]
                moving = b["iou"] < 0.85 or b["move"] > 2.0
                print(f"[{t:6.2f}s] area={b['area']:6d} box={b['box']} "
                      f"iou={b['iou']:.2f} move={b['move']:.1f} "
                      f"moving={moving}")
            else:
                print(f"[{t:6.2f}s] no blob")
            if saved < 16 and t in (54, 58, 62, 66, 68, 69, 70, 71, 72,
                                    74, 76, 78, 80, 81, 82, 84):
                im = refv.copy()
                if blobs:
                    b = blobs[0]
                    x, y, w, h = b["box"]
                    cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 0), 3)
                cv2.putText(im, f"{t:g}s", (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 255, 255), 2)
                cv2.imwrite(os.path.join(OUT, f"hose8_{t:g}.jpg"), im,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                saved += 1
            prev = blobs
        idx += 1
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""笔画判定原型 v2：黑帽提取细黑线 + 竖线列长约束。"""
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
TIMES = [float(t) for t in (sys.argv[1:] or ["30", "40", "50", "60", "70", "80", "86"])]

K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def analyses(patch: np.ndarray, shrink=5, bh_thresh=40, ratio_th=0.022, col_th=6):
    p = patch[shrink:-shrink, shrink:-shrink]
    if p.size < 100:
        return False, 0.0, 0, 0
    bh = cv2.morphologyEx(p, cv2.MORPH_BLACKHAT, K)
    line = bh > bh_thresh
    ratio = float(line.mean())
    col_max = int(line.sum(axis=0).max()) if line.size else 0
    row_max = int(line.sum(axis=1).max()) if line.size else 0
    ok = (ratio >= ratio_th and col_max >= col_th) or (ratio >= ratio_th * 1.8)
    return ok, ratio, col_max, row_max


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    targets = {int(t * fps): t for t in TIMES}
    idx = ref_f
    while targets:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in targets:
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
            v, ratios, cols = [], [], []
            for (x, y, w, h) in roi.ring_rects:
                ok_line, ratio, cmax, rmax = analyses(gray[y:y + h, x:x + w])
                v.append(ok_line)
                ratios.append(ratio)
                cols.append(cmax)
            v = np.array(v)
            r = np.array(ratios)
            print(f"t={idx / fps:5.1f}s  判定 {int(v.sum()):2d}/52   ratio 中位={np.median(r):.4f} "
                  f"p90={np.percentile(r, 90):.4f}  列长中位={int(np.median(cols))}")
            for row in range(4):
                print("    行%d: %s" % (row, "".join("1" if v[row * 13 + c] else "." for c in range(13))))
            targets.pop(idx)
        idx += 1
    cap.release()


if __name__ == "__main__":
    main()

"""笔画判定原型：在焊环 ROI 内找“细长暗连通域”来判断是否已画线。

判据：patch 内相对暗像素（< patch 中位 - 45）的连通域中存在
- 面积 >= 35
- 长宽比 >= 2.2（或长边 >= 16 且短边 <= 13）
的细长条，即视为笔迹。
"""
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
TIMES = [float(t) for t in (sys.argv[1:] or ["30", "40", "50", "60", "70", "80", "86"])]


def line_present(patch: np.ndarray, shrink=5):
    p = patch[shrink:-shrink, shrink:-shrink]
    if p.size < 100:
        return False, 0.0, 0
    med = float(np.median(p))
    dark = (p < med - 45).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    best_ratio, best_area = 0.0, 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 35:
            continue
        long_side, short_side = max(w, h), min(w, h)
        ratio = long_side / max(1, short_side)
        if long_side >= 16 and short_side <= 15 and ratio >= 2.2:
            if ratio > best_ratio:
                best_ratio, best_area = ratio, int(area)
    return best_ratio > 0, best_ratio, best_area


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
            verdicts, areas = [], []
            for (x, y, w, h) in roi.ring_rects:
                ok_line, ratio, area = line_present(gray[y:y + h, x:x + w])
                verdicts.append(ok_line)
                areas.append(area)
            v = np.array(verdicts)
            print(f"t={idx / fps:5.1f}s  判定已画线 {int(v.sum()):2d}/52    明细(每行13):")
            for r in range(4):
                print("    行%d: %s" % (r, "".join("1" if v[r * 13 + c] else "." for c in range(13))))
            targets.pop(idx)
        idx += 1
    cap.release()


if __name__ == "__main__":
    main()

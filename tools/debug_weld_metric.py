"""调试：导出指定焊环在若干时刻的灰度统计（验证“笔迹”判据）。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
TIMES = [30.0, 40.0, 55.0, 70.0, 86.0]
RING_IDX = [0, 1, 2, 13, 14, 26]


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
    while targets and idx < int(max(TIMES) * fps) + 5:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in targets:
            rect = roi.to_rectified(frame, tracker.frame_to_ref_distance() if False else
                                    tracker.frame_to_ref_matrix())
            gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
            print(f"\n=== t={idx / fps:.1f}s ===")
            for ri in RING_IDX:
                x, y, w, h = roi.ring_rects[ri]
                p = gray[y + 6:y + h - 6, x + 6:x + w - 6]
                blur = cv2.GaussianBlur(p, (5, 5), 0)
                t_otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                blob = blur > t_otsu
                frac = float(blob.mean())
                bm = float(blur[blob].mean()) if blob.any() else 0.0
                dark_in = float(((blur < bm - 55) & blob).sum() / max(1, blob.sum()))
                print(f"  环{ri:2d} p10={np.percentile(blur,10):5.1f} p50={np.percentile(blur,50):5.1f} "
                      f"p90={np.percentile(blur,90):5.1f} max={blur.max():5.1f} "
                      f"otsu={t_otsu:5.1f} blob占比={frac:.2f} 斑内均值={bm:5.1f} 斑内暗={dark_in:.3f}")
        idx += 1
    cap.release()


if __name__ == "__main__":
    main()

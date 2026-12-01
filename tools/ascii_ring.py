"""把某个焊环在矫正图中的灰度以 ASCII 图打印出来，直接观察笔迹与掩膜效果。"""
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
T = float(sys.argv[1]) if len(sys.argv) > 1 else 86.0
RINGS = [int(v) for v in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["1", "14", "0"])]

CH = " .:-=+*#%@"


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)
    idx = ref_f
    target = int(T * fps)
    while idx <= target:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx == target:
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
            for ri in RINGS:
                x, y, w, h = roi.ring_rects[ri]
                p = gray[y:y + h, x:x + w]
                med = float(np.median(p))
                print(f"\n=== 环{ri} rect=({x},{y},{w},{h}) 中位={med:.0f} 最小={p.min()} "
                      f"最大={p.max()} 暗阈={med - 45:.0f} ===")
                for yy in range(0, p.shape[0], 2):
                    row = ""
                    for xx in range(0, p.shape[1], 2):
                        v = int(p[yy, xx])
                        v = max(0, min(255, v))
                        if v < med - 45:
                            row += "#"
                        else:
                            row += CH[min(9, v * 10 // 256)]
                    print("   " + row)
        idx += 1
    cap.release()


if __name__ == "__main__":
    main()

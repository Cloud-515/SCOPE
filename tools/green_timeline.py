"""统计两条长边带内的绿色像素占比随时间的变化，判断塑料尺何时出现。"""
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
STEP = 10


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)
    rects = [e.rect_in(roi.H_board) for e in roi.long_edges]
    # 整幅矫正图的绿色占比也一并统计（看尺子是否出现在别处）
    print("时刻   远长边绿色   近长边绿色   全图绿色   说明")
    last = -99
    idx = ref_f
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if (idx - ref_f) % STEP == 0:
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
            g = ((hsv[:, :, 0] > 35) & (hsv[:, :, 0] < 95) &
                 (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 70))
            vals = []
            for (x, y, w, h) in rects:
                vals.append(float(g[y:y + h, x:x + w].mean()))
            t = idx / fps
            if t - last >= 1.0:
                last = t
                tag = ""
                if max(vals) > 0.05:
                    tag = "← 长边出现明显绿色"
                print(f"{t:6.1f}  {vals[0]:10.4f}  {vals[1]:10.4f}  {g.mean():9.4f}  {tag}")
        idx += 1
    cap.release()


if __name__ == "__main__":
    main()

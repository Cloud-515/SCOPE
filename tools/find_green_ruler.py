"""在稳像坐标系下追踪“翠绿色物体”（塑料尺）在工件区域内的出现情况与轨迹。"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
STEP = 5


def main() -> None:
    roi = json.load(open("config/roi.json", encoding="utf-8"))
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ref_f = int(roi["reference_time"] * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)
    board = np.array(roi["roi_main_board"]["quad"], dtype=np.float32) * tracker.scale

    print("时刻   绿色像素数  最大色块 bbox(参考坐标)  面积")
    last_report = -99
    for fi in range(ref_f, total, 2):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            break
        tracker.update(fr)
        if (fi - ref_f) % STEP:
            continue
        warped = tracker.warp_to_reference(fr)
        hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        for lo, hi, name in [(35, 85, "绿(中)"), (25, 95, "绿(宽)")]:
            m = ((H > lo) & (H < hi) & (S > 70) & (V > 60)).astype(np.uint8)
            inside = np.zeros_like(m)
            cv2.fillPoly(inside, [np.int32(board)], 1)
            m = m * inside
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best = None
            for c in cnts:
                a = cv2.contourArea(c)
                if best is None or a > best[0]:
                    best = (a, cv2.boundingRect(c))
            t = fi / fps
            if t - last_report >= 2.0:
                last_report = t
                if best and best[0] > 400:
                    x, y, w, h = best[1]
                    print(f"{t:6.1f} {name} n={int(m.sum())} bbox(参考)=({x*2},{y*2},{w*2},{h*2}) 面积={best[0]*4:.0f}")
                else:
                    print(f"{t:6.1f} {name} —— 无明显绿色块 (像素 {int(m.sum())})")
        if fi > ref_f + 30 * 90:
            break
    cap.release()


if __name__ == "__main__":
    main()

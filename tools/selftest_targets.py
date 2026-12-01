"""自测目标定位模块：注册表 + 手部/涂抹器在真实帧上的表现。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig  # noqa: E402
from scope.targets import describe_all, make_target, target_choices  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
TIMES = [8.0, 18.0, 30.0, 45.0, 62.0, 72.0, 84.0]


def main() -> None:
    print("=== 注册表 ===")
    for tid, name in target_choices():
        print(f"  {tid:<12} {name}")
    print()

    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    hand = make_target("hand")
    app = make_target("applicator")
    want = {int(t * fps): t for t in TIMES}
    idx = ref_f
    print("时刻    手部位置(矫正图坐标)                 涂抹器末端            说明")
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in want:
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
            hp = hand.update(rect, hsv, gray, idx / fps)
            ap = app.update(rect, hsv, gray, idx / fps)
            hs = ", ".join(f"({x:.0f},{y:.0f})" for x, y in hp) or "—"
            as_ = ", ".join(f"({x:.0f},{y:.0f})" for x, y in ap) or "—"
            print(f"{idx / fps:6.1f}  {hs:<34} {as_:<20} {hand.last_info} / {app.last_info}")
            want.pop(idx)
        idx += 1
    cap.release()
    print("\n=== 说明文本 ===")
    print(describe_all()[:500])


if __name__ == "__main__":
    main()

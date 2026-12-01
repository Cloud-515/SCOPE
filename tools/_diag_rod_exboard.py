"""对照实验：rod_tool 的 exclude_board 开关，在吸尘时刻 72s 的定位差异。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.tracking import SceneTracker
from scope.targets import make_target

VIDEO = "参考视频.mp4"
REF_T = 15.0
TARGET_T = 72.0
OUT = os.path.join("frames", "_diag")


def main():
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(REF_T * fps)))
    ok, ref = cap.read()
    assert ok
    tracker = SceneTracker(ref, scale=0.5)
    tracker.reset(ref)
    idx = int(round(REF_T * fps))
    end = int(round(TARGET_T * fps))
    while idx < end:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        idx += 1
    ok, frame = cap.read()
    tracker.update(frame)
    ref_view = tracker.warp_to_reference(frame)
    cv2.imwrite(os.path.join(OUT, "ref_72.png"), ref_view)
    hsv = cv2.cvtColor(ref_view, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(ref_view, cv2.COLOR_BGR2GRAY)

    hand = make_target("hand")
    hp = hand.update(ref_view, hsv, gray, TARGET_T)
    print("hands:", [(round(x, 1), round(y, 1)) for x, y in hp], "|", hand.last_info)

    # 作业区（参考视图坐标，0.5 倍）：用 CL01 的板面四点
    board = [[229.4, 317.2], [1621.2, 244.8], [1833.4, 623.7], [84.6, 731.8]]
    board_view = [[x * 0.5, y * 0.5] for x, y in board]

    for ex in (1, 0):
        rod = make_target("rod_tool", {"exclude_board": ex})
        rod.set_work_area(board_view)
        pts = rod.update(ref_view, hsv, gray, TARGET_T, deps={"hand": hp})
        out = ref_view.copy()
        for x, y in hp:
            cv2.circle(out, (int(x), int(y)), 10, (0, 255, 255), 2)
        for x, y in pts:
            cv2.drawMarker(out, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
        p = os.path.join(OUT, "rod_exboard%d.png" % ex)
        cv2.imwrite(p, out)
        print("exclude_board=%d -> %s | %s | %s" %
              (ex, [(round(x, 1), round(y, 1)) for x, y in pts], rod.last_info, p))
    cap.release()


if __name__ == "__main__":
    main()

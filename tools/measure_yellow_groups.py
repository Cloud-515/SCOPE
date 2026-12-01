"""客观测量：黄色连通域分组统计（吸尘器杆 vs 工件 FPC 条）。

不靠人工采样点，直接按"是否在工件区内 / 离手距离 / 细长程度"分组，
比较两组的 HSV 与形状，判断能否稳定区分。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig  # noqa: E402
from scope.targets import make_target  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
TIMES = [66.0, 70.0, 74.0, 78.0, 82.0]


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)
    hand_t = make_target("hand")
    board = np.array(roi.board_quad, np.float32) * 0.5

    want = {int(t * fps): t for t in TIMES}
    idx = ref_f
    print(f"{'时刻':>6} | {'组':<14}{'面积':>8}{'长宽比':>8}{'离手px':>8}{'H':>5}{'S':>5}{'V':>5}")
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in want:
            t = idx / fps
            view = tracker.warp_to_reference(frame)
            hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
            hands = hand_t.update(view, hsv, gray, t)
            yellow = ((hsv[:, :, 0] > 15) & (hsv[:, :, 0] < 40) &
                      (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 90)).astype(np.uint8) * 255
            yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            n, lab, stats, cent = cv2.connectedComponentsWithStats(yellow, 8)
            rows = []
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area < 120:
                    continue
                pts = cv2.findNonZero((lab == i).astype(np.uint8))
                rect = cv2.minAreaRect(pts)
                (cx, cy), (rw, rh), _ = rect
                elong = max(rw, rh) / max(1.0, min(rw, rh))
                inside = cv2.pointPolygonTest(np.int32(board), (float(cx), float(cy)), False) >= 0
                dmin = min([np.hypot(cx - hx, cy - hy) for hx, hy in hands] or [9999])
                m = (lab == i)
                med_h = float(np.median(hsv[:, :, 0][m]))
                med_s = float(np.median(hsv[:, :, 1][m]))
                med_v = float(np.median(hsv[:, :, 2][m]))
                grp = ("工件内(FPC)" if inside else "工件外(工具?)") + \
                      ("·近手" if dmin < 200 else "")
                rows.append((grp, area, elong, dmin, med_h, med_s, med_v))
            rows.sort(key=lambda r: r[3])
            for r in rows[:6]:
                print(f"{t:6.0f} | {r[0]:<14}{r[1]:>8}{r[2]:>8.1f}{r[3]:>8.0f}"
                      f"{r[4]:>5.0f}{r[5]:>5.0f}{r[6]:>5.0f}")
            if not rows:
                print(f"{t:6.0f} | 无黄色连通域")
            want.pop(idx)
        idx += 1
    cap.release()
    print("\n判读：若「工件外·近手」组的 H/S/V 与「工件内(FPC)」组明显不同，说明颜色可分；")
    print("      若接近，则需用「与手相邻 + 细长 + 在工件上沿」等几何约束来区分。")


if __name__ == "__main__":
    main()

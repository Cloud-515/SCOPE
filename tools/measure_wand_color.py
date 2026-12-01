"""测量吸尘器杆（黄黑相间）与工件黄色 FPC 条的 HSV 差异，判断能否用颜色区分。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig  # noqa: E402
from scope.targets import make_target  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
T = 74.0


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)
    idx = ref_f
    while idx < int(T * fps):
        ok, f = cap.read()
        if not ok:
            break
        tracker.update(f)
        idx += 1
    ok, frame = cap.read()
    tracker.update(frame)
    view = tracker.warp_to_reference(frame)
    cap.release()

    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    hands = make_target("hand").update(view, hsv, gray, T)
    print(f"手位置: {[(round(x), round(y)) for x, y in hands]}")

    # 手工标注的几个采样点（基于 t=74 的邻域裁剪图换算：裁剪起点 + 局部坐标/2）
    # 邻域起点约 (672-190, 130-190) = (482, -60) -> 用图像坐标直接给
    samples = {
        "吸尘器杆-黄段": (700, 250, 14, 14),
        "吸尘器杆-黑段": (690, 285, 10, 10),
        "吸尘器吸头(触工件)": (712, 300, 12, 12),
        "工件FPC黄条1": (700, 330, 30, 12),
        "工件FPC黄条2": (500, 250, 30, 12),
        "蓝色工服": (600, 60, 30, 30),
        "手套": (665, 128, 20, 20),
    }
    print(f"\n{'采样点':<20}{'H中位':>7}{'S中位':>7}{'V中位':>7}   BGR中位")
    for name, (x, y, w, h) in samples.items():
        p = hsv[y:y + h, x:x + w]
        b = view[y:y + h, x:x + w]
        if p.size == 0:
            print(f"{name:<20} 越界")
            continue
        med = np.median(b.reshape(-1, 3), axis=0)
        print(f"{name:<20}{np.median(p[:, :, 0]):>7.0f}{np.median(p[:, :, 1]):>7.0f}"
              f"{np.median(p[:, :, 2]):>7.0f}   "
              f"B{med[0]:5.0f} G{med[1]:5.0f} R{med[2]:5.0f}")

    # 顺便统计：全图黄色掩膜里，工件区域内外各占多少
    board = np.array(roi.board_quad, np.float32) * 0.5
    yellow = ((hsv[:, :, 0] > 15) & (hsv[:, :, 0] < 40) &
              (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 90))
    inb = np.zeros_like(yellow, np.uint8)
    cv2.fillPoly(inb, [np.int32(board)], 1)
    print(f"\n黄色像素：工件区内 {int((yellow & (inb > 0)).sum())}，"
          f"工件区外 {int((yellow & (inb == 0)).sum())}")
    print("（吸尘器杆在工件区外/上沿，FPC 条在工件区内 → 位置可辅助区分）")


if __name__ == "__main__":
    main()

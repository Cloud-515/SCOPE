"""扫描 MOG2 参数，使“吸尘阶段”的前景占比处于合理区间（只包含手/吸头，而非全图）。"""
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
T0, T1 = 55.0, 86.0
STRIDE = 3


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    # 采集矫正图序列
    frames = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(T0 * fps))
    idx = int(T0 * fps)
    while idx <= int(T1 * fps):
        ok, f = cap.read()
        if not ok:
            break
        tracker.update(f)
        if (idx - int(T0 * fps)) % STRIDE == 0:
            rect = roi.to_rectified(f, tracker.frame_to_ref_matrix())
            frames.append(cv2.resize(rect, (650, 215), interpolation=cv2.INTER_AREA))
        idx += 1
    cap.release()
    print(f"采集 {len(frames)} 帧（{T0}~{T1}s，尺寸 650x215）")

    print(f"{'history':>8} {'varTh':>6} {'lr':>7} {'dilate':>7} | 前景占比 中位/均值/p90")
    for history in (120, 300):
        for var_th in (32, 48, 64):
            for lr in (0.002, 0.008, 0.02):
                for dilate in (3, 7):
                    bg = cv2.createBackgroundSubtractorMOG2(history=history,
                                                            varThreshold=var_th,
                                                            detectShadows=False)
                    ratios = []
                    for i, fr in enumerate(frames):
                        fg = bg.apply(fr, learningRate=lr)
                        if dilate > 1:
                            fg = cv2.dilate(fg, np.ones((dilate, dilate), np.uint8))
                        ratios.append(float((fg > 60).mean()))
                    r = np.array(ratios[len(ratios) // 3:])   # 丢掉前 1/3 的收敛期
                    print(f"{history:>8} {var_th:>6} {lr:>7} {dilate:>7} | "
                          f"{np.median(r):.3f}/{r.mean():.3f}/{np.percentile(r, 90):.3f}")


if __name__ == "__main__":
    main()

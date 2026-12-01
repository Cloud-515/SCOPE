"""自适应画线判据的全时间线仿真（使用与主程序一致的参考帧与跟踪方式）。

参考帧取 config/roi.json 的 reference_time，先反向跟踪到起始时刻，再正向逐帧评估。
"""
import sys
from collections import deque

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
START_T = 6.0
STEP = 3
K = 13
BH = 45
SHRINK = 5
CONFIRM = 6
ABS_MIN = 0.028
BASE_PCT = 25
BASE_FACTOR = 1.8


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    start_f = int(START_T * fps)
    # 反向跟踪
    chunk = 240
    end = ref_f - 1
    while end >= start_f:
        s = max(start_f, end - chunk + 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, s)
        frames = []
        for _ in range(end - s + 1):
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        for k in range(len(frames) - 1, -1, -1):
            tracker.update(frames[k])
        end = s - 1
    tracker.reset(ref)

    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K, K))
    hist = [deque(maxlen=80) for _ in roi.ring_rects]
    base_hist = [deque(maxlen=40) for _ in roi.ring_rects]
    base_med: list[float | None] = [None] * len(roi.ring_rects)
    hit = [0] * len(roi.ring_rects)
    marked = [False] * len(roi.ring_rects)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    idx = start_f
    last_print = -99.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if (idx - start_f) % STEP == 0:
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
            bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kern)
            for i, (x, y, w, h) in enumerate(roi.ring_rects):
                ys, xs = y + SHRINK, x + SHRINK
                patch = gray[ys:y + h - SHRINK, xs:x + w - SHRINK]
                p = bh[ys:y + h - SHRINK, xs:x + w - SHRINK]
                if patch.size == 0:
                    continue
                pmed = float(np.median(patch))
                if base_med[i] is None:
                    if len(base_hist[i]) >= 20:
                        base_med[i] = float(np.median(base_hist[i]))
                    else:
                        base_hist[i].append(pmed)
                        continue
                # 遮挡保护：整块明显变暗（手/抹布压住）时不计分
                if pmed < base_med[i] * 0.65:
                    hit[i] = max(0, hit[i] - 2)
                    continue
                ratio = float((p > BH).mean()) if p.size else 0.0
                dq = hist[i]
                base = float(np.percentile(dq, BASE_PCT)) if len(dq) >= 20 else 0.0
                th = max(ABS_MIN, base * BASE_FACTOR)
                if ratio > th:
                    hit[i] += 1
                else:
                    hit[i] = max(0, hit[i] - 1)
                if hit[i] >= CONFIRM:
                    marked[i] = True
                if not marked[i] and ratio <= th:
                    dq.append(ratio)
            t = idx / fps
            if t - last_print >= 2.0:
                last_print = t
                rows = "".join(str(sum(1 for c in range(13) if marked[r * 13 + c])) + "|" for r in range(4))
                print(f"t={t:5.1f}s 已画线 {sum(marked):2d}/52   {rows}")
        idx += 1
    cap.release()


if __name__ == "__main__":
    main()

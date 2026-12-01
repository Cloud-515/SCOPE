"""验证“相对基线变化量”作为画线判据：先采集基线，再在各时刻统计每个焊环的变化像素占比。

用法: python tools/tune_weld_diff.py [基线起始秒] [基线结束秒]
"""
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
BASE_T0, BASE_T1 = 6.5, 9.0
TIMES = [10, 14, 18, 22, 26, 30, 35, 40, 45, 50, 55, 60, 64, 68, 72, 76, 80, 84, 87]


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    # 反向跟踪到基线起点
    start_f = int(BASE_T0 * fps)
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

    # 正向：先采基线，再统计
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    idx = start_f
    base_stack = []
    base_gray = None
    stats = {}
    t1 = int(BASE_T1 * fps)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        if idx < t1:
            base_stack.append(gray.astype(np.float32))
            if idx == t1 - 1:
                base_gray = np.median(np.stack(base_stack), axis=0)
            idx += 1
            continue
        if idx in [int(t * fps) for t in TIMES]:
            diffs = []
            for (x, y, w, h) in roi.ring_rects:
                ys, xs = y + 5, x + 5
                p = gray[ys:y + h - 5, xs:x + w - 5].astype(np.float32)
                b = base_gray[ys:y + h - 5, xs:x + w - 5]
                # 基线中的焊点白斑（亮区）
                mark = (b > 185).astype(np.uint8)
                if mark.sum() >= 20:
                    mark = cv2.dilate(mark, np.ones((5, 5), np.uint8))
                    base_mean = float(b[mark > 0].mean())
                    dark_in = float((p[mark > 0] < base_mean - 55).mean())
                else:
                    dark_in = 0.0
                # 归一化差分（扣除整体亮度漂移）
                d = p - b
                d -= np.median(d)
                diffs.append((dark_in, float((np.abs(d) > 60).mean()), float(np.median(np.abs(d)))))
            stats[idx] = diffs
        idx += 1
    cap.release()

    print("时刻   白斑内笔画占比: 中位/均值/max   >=0.15 的焊环数   归一化差分中位")
    for i in sorted(stats):
        arr = np.array([d[0] for d in stats[i]])
        md = np.array([d[2] for d in stats[i]])
        print(f"{i / fps:6.1f}  {np.median(arr):.4f}/{arr.mean():.4f}/{arr.max():.4f}    "
              f"{int((arr >= 0.15).sum()):2d}/52            {np.median(md):6.1f}")

    # 打印最后时刻的逐环明细
    last = sorted(stats)[-1]
    print(f"\nt={last / fps:.1f}s 逐环“白斑内笔画占比”：")
    arr = np.array([d[0] for d in stats[last]])
    for r in range(4):
        print("  行%d: %s" % (r, " ".join(f"{arr[r * 13 + c]:.3f}" for c in range(13))))
    first = sorted(stats)[0]
    print(f"\nt={first / fps:.1f}s 逐环“白斑内笔画占比”（对照）：")
    arr = np.array([d[0] for d in stats[first]])
    for r in range(4):
        print("  行%d: %s" % (r, " ".join(f"{arr[r * 13 + c]:.3f}" for c in range(13))))


if __name__ == "__main__":
    main()

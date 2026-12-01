"""对 SceneTracker 各步骤做耗时剖析，定位性能瓶颈。"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.tracking import SceneTracker, _compose, _sane_update  # noqa: E402

VIDEO = "参考视频.mp4"
REF_T = 26.4
N = 120
REPEAT = 3


def bench(label, fn, n=N, **kw):
    fn()  # 预热
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    dt = (time.perf_counter() - t0) / n * 1000
    print(f"  {label:34s} {dt:8.3f} ms")
    return dt


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(REF_T * fps))
    ok, ref = cap.read()
    cap.release()
    print(f"参考帧 {ref.shape[1]}x{ref.shape[0]}")

    calib = []
    t0 = time.perf_counter()
    for _ in range(20):
        tracker = SceneTracker(ref, scale=0.5)
    print(f"SceneTracker 构造耗时 {((time.perf_counter()-t0)/20)*1000:.2f} ms (含 ORB 初始化)")

    tracker = SceneTracker(ref, scale=0.5)
    gray_full = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray_full, (960, 540), interpolation=cv2.INTER_AREA)

    print("\n[单步耗时]")
    bench("cvtColor+resize 1080p->540p", lambda: cv2.resize(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (960, 540), interpolation=cv2.INTER_AREA))
    bench("cvtColor only", lambda: cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), N)
    bench("resize only 1080p->540p", lambda: cv2.resize(gray_full, (960, 540), interpolation=cv2.INTER_AREA))
    pts = cv2.goodFeaturesToTrack(small, maxCorners=260, qualityLevel=0.01, minDistance=12, blockSize=7).reshape(-1, 2).astype(np.float32)
    print(f"  特征点数 = {len(pts)}")
    lk = dict(winSize=(17, 17), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    bench("calcOpticalFlowPyrLK (260点,540p)", lambda: cv2.calcOpticalFlowPyrLK(small, small, pts, None, **lk))
    nxt = cv2.calcOpticalFlowPyrLK(small, small, pts, None, **lk)[0].reshape(-1, 2)
    bench("findHomography RANSAC", lambda: cv2.findHomography(pts, nxt, cv2.RANSAC, 2.5, maxIters=3000, confidence=0.995))
    bench("estimateAffinePartial2D RANSAC", lambda: cv2.estimateAffinePartial2D(pts, nxt, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=2000, confidence=0.995))
    bench("goodFeaturesToTrack(260,540p)", lambda: cv2.goodFeaturesToTrack(small, maxCorners=260, qualityLevel=0.01, minDistance=12, blockSize=7))
    orb = cv2.ORB_create(1200)
    bench("ORB detect+compute 540p(1200)", lambda: orb.detectAndCompute(small, None), N=30)
    small360 = cv2.resize(gray_full, (768, 432), interpolation=cv2.INTER_AREA)
    bench("ORB detect+compute 432p(1200)", lambda: orb.detectAndCompute(small360, None), N=30)
    small270 = cv2.resize(gray_full, (480, 270), interpolation=cv2.INTER_AREA)
    bench("ORB detect+compute 270p(1200)", lambda: orb.detectAndCompute(small270, None), N=30)
    bench("warpPerspective 540p out", lambda: cv2.warpPerspective(ref, np.eye(3), (960, 540), flags=cv2.INTER_LINEAR))
    bench("warpAffine 540p out", lambda: cv2.warpAffine(ref, np.eye(2, 3), (960, 540), flags=cv2.INTER_LINEAR))

    # 趋势：连续 update 的真实平均（逐帧处理 vs 跳帧）
    print("\n[update() 端到端]")
    for stride in (1, 6):
        cap = cv2.VideoCapture(VIDEO)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(REF_T * fps))
        tracker = SceneTracker(ref, scale=0.5)
        times = []
        parts = {}
        for i in range(180):
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride:
                continue
            t0 = time.perf_counter()
            tracker.update(frame)
            times.append((time.perf_counter() - t0) * 1000)
            for k, v in tracker.breakdown.items():
                parts.setdefault(k, []).append(v)
        cap.release()
        print(f"  步长 {stride}: 平均 {np.mean(times):.2f} ms 中位 {np.median(times):.2f} ms 最大 {np.max(times):.2f} ms")
        detail = "  ".join(f"{k}={np.mean(v):.2f}" for k, v in parts.items())
        print(f"    分项均值(ms): {detail}")


if __name__ == "__main__":
    main()

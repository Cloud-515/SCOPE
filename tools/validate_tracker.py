"""全片跟踪精度验证：逐帧跟踪，并定期与 ORB 直接估计比对，输出误差随时间的曲线数据。

以 t=26.4s（工件完整可见）为参考帧，从参考帧开始向前处理到片尾。
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
REF_T = 26.4
PROBE_EVERY = 30


def corner_err(tracker, M_ref, shape):
    h, w = shape[:2]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    pts = corners * tracker.scale

    def ap(M):
        hom = np.hstack([pts, np.ones((4, 1))])
        if M.shape[0] == 2:
            return hom @ M.T
        p = hom @ M.T
        return p[:, :2] / p[:, 2:3]

    return float(np.mean(np.linalg.norm(ap(tracker.matrix) - ap(M_ref), axis=1))) / tracker.scale


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(REF_T * fps))
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    t0 = time.perf_counter()
    times, errs, lost = [], [], 0
    rows = []
    for fi in range(int(REF_T * fps) + 1, total):
        ok, frame = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        r = tracker.update(frame)
        times.append((time.perf_counter() - t) * 1000)
        if not r.ok:
            lost += 1
        if (fi - int(REF_T * fps)) % PROBE_EVERY == 0:
            M_ref, n_inl = tracker._estimate_direct(tracker._prepare(frame))
            if M_ref is not None and n_inl >= 20:
                e = corner_err(tracker, M_ref, frame.shape)
                errs.append(e)
                rows.append((fi / fps, e, n_inl, float(np.hypot(tracker.matrix[0, 0], tracker.matrix[1, 0])),
                             float(np.degrees(np.arctan2(tracker.matrix[1, 0], tracker.matrix[0, 0])))))
    cap.release()
    elapsed = time.perf_counter() - t0

    print(f"总帧数 {len(times)}  耗时 {elapsed:.1f}s  平均 {np.mean(times):.2f} ms/帧 "
          f"中位 {np.median(times):.2f} p95 {np.percentile(times, 95):.2f} 最大 {np.max(times):.2f}")
    print(f"跟踪失锁帧数 {lost} ({lost / len(times) * 100:.2f}%)")
    print(f"与 ORB 直接估计的角点误差: 平均 {np.mean(errs):.2f} px 中位 {np.median(errs):.2f} "
          f"p95 {np.percentile(errs, 95):.2f} 最大 {np.max(errs):.2f} px")
    print("\n时间(s)   角点误差px  内点  累计缩放  累计旋转°")
    for t, e, n, s, a in rows[::8]:
        print(f"{t:7.1f} {e:11.2f} {n:6d} {s:9.4f} {a:9.2f}")


if __name__ == "__main__":
    main()

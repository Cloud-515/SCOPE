"""跟踪器逐帧诊断：统计成功/失败/重定位次数与特征点数量，定位不稳定原因。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
REF_T = 26.4


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(REF_T * fps))
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    n_ok = n_fail = n_re = 0
    pts_hist = []
    fail_runs = []
    run = 0
    rows = []
    for i in range(300):
        ok, frame = cap.read()
        if not ok:
            break
        r = tracker.update(frame)
        pts_hist.append(r.point_count)
        dbg = dict(tracker.debug)
        dbg.update({"pts": r.point_count, "inl": r.inliers, "ok": r.ok, "re": r.reanchored})
        if i % 10 == 0 or (130 <= i <= 150):
            print(f"  帧{i:4d} " + " ".join(f"{k}={v}" for k, v in dbg.items()))
        if r.ok:
            n_ok += 1
            if run:
                fail_runs.append(run)
            run = 0
        else:
            n_fail += 1
            run += 1
        if r.reanchored:
            n_re += 1
        rows.append((i, r.point_count, r.inliers, r.ok, r.reanchored))
    cap.release()

    print(f"成功 {n_ok} 帧 / 失败 {n_fail} 帧 / 重定位 {n_re} 次")
    print(f"特征点数量: 最小 {min(pts_hist)} 中位 {int(np.median(pts_hist))} 最大 {max(pts_hist)}")
    re_idx = [r[0] for r in rows if r[4]]
    print(f"重定位帧号: {re_idx[:40]}")
    print(f"重定位帧间隔: {np.diff(re_idx)[:40] if len(re_idx) > 1 else 'n/a'}")
    if fail_runs:
        print(f"连续失败段: {fail_runs[:20]}  （共 {len(fail_runs)} 段）")
    print("\n前 20 帧明细 (帧序, 点数, 内点, 成功, 重定位):")
    for row in rows[:20]:
        print("   ", row)


if __name__ == "__main__":
    main()

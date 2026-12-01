"""逐帧打印跟踪器内部状态，调试光流路径为何失锁。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.tracking import SceneTracker, _apply  # noqa: E402

VIDEO = "参考视频.mp4"
REF_T = 26.4
N = 40


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(REF_T * fps))
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    for i in range(N):
        ok, frame = cap.read()
        if not ok:
            break
        # 手工复现 update 内部步骤
        M_prev = tracker.matrix.copy()
        gray = tracker._prepare(frame)
        inv = np.linalg.inv(np.vstack([M_prev, [0, 0, 1]]))[:2] if True else None
        pred = cv2.warpAffine(tracker.ref_gray, inv, tracker.ref_size,
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if tracker._ref_pts is None:
            tracker._ref_pts = tracker._detect_points(pred, M_prev)
        n_before = 0 if tracker._ref_pts is None else len(tracker._ref_pts)
        pts_pred = _apply(M_prev, tracker._ref_pts) if tracker._ref_pts is not None else None
        nxt, status, err = cv2.calcOpticalFlowPyrLK(
            pred, gray, pts_pred.reshape(-1, 1, 2), None, **tracker._lk_params
        )
        sel = status.reshape(-1) == 1 if status is not None else np.zeros(0, bool)
        src = tracker._ref_pts[sel]
        dst = nxt.reshape(-1, 2)[sel]
        M, n_inl = tracker._estimate_model(src, dst, 2.5) if len(src) >= 16 else (None, 0)
        r = tracker.update(frame)
        sd = "n/a" if M is None else f"{np.hypot(M[0,0],M[1,0]):.4f}/{np.degrees(np.arctan2(M[1,0],M[0,0])):+.2f}°/({M[0,2]:+.1f},{M[1,2]:+.1f})"
        print(f"帧{i:3d} 点={n_before:3d} LK成功={int(sel.sum()):3d} 内点={n_inl:3d} "
              f"直接估计:[缩放/旋转/平移]={sd} | update(): ok={r.ok} inl={r.inliers} pts={r.point_count} "
              f"re={r.reanchored} 跳变校验={tracker.debug.get('sane', '?')}")
    cap.release()


if __name__ == "__main__":
    main()

"""跟踪器配置扫描：以“ORB 直接估计”为精度基准，评估不同配置的误差与耗时。

指标：
- corner_err: 参考帧四角经跟踪变换投影到当前帧后，与 ORB 直接估计结果的平均偏差（原始像素）
- lk_ok: 光流路径成功的帧占比（失败会触发较贵的重定位）
- ms: 平均单帧跟踪耗时
"""
import itertools
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
REF_T = 26.4
N_FRAMES = 420
PROBE_EVERY = 30  # 每多少帧做一次 ORB 直接估计作为基准


def corner_error(tracker, M_ref, frame_shape):
    """参考帧四角在两种变换下的偏差（原始像素）。"""
    h, w = frame_shape[:2]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    pts = corners * tracker.scale

    def apply(M):
        hom = np.hstack([pts, np.ones((4, 1))])
        if M.shape[0] == 2:
            return hom @ M.T
        p = hom @ M.T
        return p[:, :2] / p[:, 2:3]

    a = apply(tracker.matrix)
    b = apply(M_ref)
    return float(np.mean(np.linalg.norm(a - b, axis=1))) / tracker.scale


def run(cfg, frames, ref):
    tracker = SceneTracker(ref, **cfg)
    errs, times, lk_ok = [], [], 0
    for i, frame in enumerate(frames):
        t0 = time.perf_counter()
        r = tracker.update(frame)
        times.append((time.perf_counter() - t0) * 1000)
        if r.reanchored is False and r.ok:
            lk_ok += 1
        if i % PROBE_EVERY == 0:
            gray = tracker._prepare(frame)
            M_ref, n_inl = tracker._estimate_direct(gray)
            if M_ref is not None and n_inl >= 20:
                errs.append(corner_error(tracker, M_ref, frame.shape))
    return {
        "ms": float(np.mean(times)),
        "med_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "err": float(np.mean(errs)) if errs else float("nan"),
        "err_max": float(np.max(errs)) if errs else float("nan"),
        "lk_ratio": lk_ok / len(frames),
    }


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(REF_T * fps))
    ok, ref = cap.read()
    frames = []
    for _ in range(N_FRAMES):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    print(f"参考帧 t={REF_T}s，评测 {len(frames)} 帧\n")

    grid = list(itertools.product(
        ["homography", "similarity"],   # model
        [0.5, 0.35],                    # detect_scale
        [260, 400],                     # n_features
        [60, 180],                      # reanchor_interval
        [False, True],                  # use_static_mask
    ))
    print(f"{'模型':>10} {'检点尺度':>8} {'点数':>5} {'重定位':>7} {'静态掩膜':>8} "
          f"{'平均ms':>7} {'中位ms':>7} {'p95ms':>7} {'角点误差px':>10} {'最大px':>7} {'LK成功率':>8}")
    results = []
    for model, dscale, nfeat, re_int, mask in grid:
        cfg = dict(scale=0.5, model=model, n_features=nfeat, detect_scale=dscale,
                   reanchor_interval=re_int, use_static_mask=mask)
        m = run(cfg, frames, ref)
        results.append((cfg, m))
        print(f"{model:>10} {dscale:>8} {nfeat:>5} {re_int:>7} {str(mask):>8} "
              f"{m['ms']:>7.2f} {m['med_ms']:>7.2f} {m['p95_ms']:>7.2f} "
              f"{m['err']:>10.2f} {m['err_max']:>7.2f} {m['lk_ratio']:>8.2f}")

    best = min(results, key=lambda r: (r[1]["err"] + 0.02 * r[1]["ms"]))
    print("\n综合最优配置：", best[0], "->", {k: round(v, 3) for k, v in best[1].items()})


if __name__ == "__main__":
    main()

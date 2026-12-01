"""笔画判据参数扫描：在“划线前/划线后”若干帧上评估不同阈值的区分度。"""
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
TIMES = [20.0, 24.0, 28.0, 32.0, 40.0, 50.0, 62.0, 76.0, 86.0]
KERNELS = [9, 11, 13]
BH_THRESH = [40, 50, 60]
RATIO_TH = [0.02, 0.03, 0.04]
COL_TH = [0, 6, 9]
SHRINK = 5


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    # 采集各时刻的矫正图
    targets = {int(t * fps): t for t in TIMES}
    grays = {}
    idx = ref_f
    while targets:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in targets:
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            grays[idx] = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY).copy()
            targets.pop(idx)
        idx += 1
    cap.release()

    # 预计算各核的黑帽
    bh_cache = {}
    for k in KERNELS:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        for i, g in grays.items():
            bh_cache[(k, i)] = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kern)

    def counts(k, bh_th, ratio_th, col_th):
        out = []
        for i in sorted(grays):
            v = 0
            for (x, y, w, h) in roi.ring_rects:
                p = bh_cache[(k, i)][y + SHRINK:y + h - SHRINK, x + SHRINK:x + w - SHRINK]
                if p.size < 50:
                    continue
                line = p > bh_th
                ratio = float(line.mean())
                cmax = int(line.sum(axis=0).max()) if line.size else 0
                if (ratio >= ratio_th and cmax >= col_th) or ratio >= ratio_th * 2.0:
                    v += 1
            out.append(v)
        return out

    print("核  bh阈值 ratio阈值 列长阈值 | " + " ".join(f"{t:5.1f}s" for t in TIMES))
    best = None
    for k in KERNELS:
        for bh_th in BH_THRESH:
            for ratio_th in RATIO_TH:
                for col_th in COL_TH:
                    c = counts(k, bh_th, ratio_th, col_th)
                    # 目标：前 4 个时刻（划线前）尽量接近 0；最后 3 个时刻尽量接近 52
                    early = sum(c[:4])
                    late = sum(c[-3:])
                    score = early - late  # 越小越好
                    line = (f"{k:2d} {bh_th:6d} {ratio_th:8.3f} {col_th:7d} | "
                            + " ".join(f"{v:5d}" for v in c))
                    if best is None or score < best[0]:
                        best = (score, line)
                    print(line)
    print("\n区分度最好的一组：", best[1], f"(评分 {best[0]})")


if __name__ == "__main__":
    main()

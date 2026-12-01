"""验证“铁片（短/长）自动分割”可行性。

思路：在工件平面矫正图上取亮银色连通域，按行带切分，统计每块的宽度并做聚类，
看宽度是否自然分成 1 个单位与 2 个单位两类（短铁片 1 个焊环 / 长铁片 2 个焊环）。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
T = float(sys.argv[1]) if len(sys.argv) > 1 else 45.0
OUT = "frames/plate_seg.png"


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)
    # 顺序推进到目标时刻
    idx = ref_f
    target = int(T * fps)
    while idx < target:
        ok, f = cap.read()
        if not ok:
            break
        tracker.update(f)
        idx += 1
    ok, frame = cap.read()
    tracker.update(frame)
    rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
    cap.release()

    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    V, S = hsv[:, :, 2], hsv[:, :, 1]
    metal = ((V > 140) & (S < 60)).astype(np.uint8) * 255
    metal = cv2.morphologyEx(metal, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    metal = cv2.morphologyEx(metal, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    vis = rect.copy()
    n, lab, stats, cent = cv2.connectedComponentsWithStats(metal, 8)
    widths = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 600 or h < 12 or h > 70:
            continue
        if w / max(h, 1) < 1.0:
            continue
        widths.append((w, x, y, h, area))
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(vis, str(w), (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    ws = np.array([w[0] for w in widths])
    print(f"t={T}s 检出金属块 {len(widths)} 个")
    if len(ws):
        print("宽度分布:", np.sort(ws))
        # 一维 k-means（k=2）看是否自然分成两类
        z = np.sort(ws).astype(np.float32).reshape(-1, 1)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
        _, labels, centers = cv2.kmeans(z, 2, None, crit, 10, cv2.KMEANS_PP_CENTERS)
        c = np.sort(centers.ravel())
        print(f"两类中心: {c[0]:.1f} / {c[1]:.1f}  比值 {c[1] / max(c[0], 1e-6):.2f}")
        cnt = [(labels.ravel() == i).sum() for i in range(2)]
        print(f"两类数量: {cnt}")
    cv2.imwrite(OUT, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    print(f"写入 {OUT}")


if __name__ == "__main__":
    main()

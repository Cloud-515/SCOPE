"""在“真实掩膜/真实 ROI”条件下复测关键算子，修正方案中的性能预算。"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"


def bench(label, fn, n=30):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    dt = (time.perf_counter() - t0) / n * 1000
    print(f"   {label:<52s} {dt:7.2f} ms")
    return dt


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)
    idx = ref_f
    while idx < int(45 * fps):
        ok, f = cap.read()
        if not ok:
            break
        tracker.update(f)
        idx += 1
    ok, frame = cap.read()
    tracker.update(frame)
    rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
    cap.release()
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)

    print(f"矫正图尺寸 {rect.shape[1]}x{rect.shape[0]}\n=== A. 手部掩膜（真实画面）===")
    b, g, r = cv2.split(rect.astype(np.int16))
    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    raw = ((r - b) > 18) & (r >= g) & (g >= b) & (hsv[:, :, 1] < 150) & (hsv[:, :, 2] > 110)
    print(f"   掩膜占比 {raw.mean() * 100:.2f}%")
    bench("颜色比较+掩膜生成（numpy 布尔运算）",
          lambda: (((r - b) > 18) & (r >= g) & (g >= b) &
                   (hsv[:, :, 1] < 150) & (hsv[:, :, 2] > 110)))
    m8 = (raw.astype(np.uint8)) * 255
    bench("morphologyEx OPEN 7x7", lambda: cv2.morphologyEx(m8, cv2.MORPH_OPEN,
                                                            np.ones((7, 7), np.uint8)))
    bench("morphologyEx CLOSE 25x25", lambda: cv2.morphologyEx(m8, cv2.MORPH_CLOSE,
                                                               np.ones((25, 25), np.uint8)))
    bench("connectedComponentsWithStats（真实掩膜）",
          lambda: cv2.connectedComponentsWithStats(m8, 8))
    small = cv2.resize(m8, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    bench("connectedComponentsWithStats（半分辨率掩膜）",
          lambda: cv2.connectedComponentsWithStats(small, 8))

    print("\n=== B. 螺丝头检测：两种方案对比（60x60 角位 ROI）===")
    corner = gray[120:180, 1100:1160]
    print(f"   ROI 形状 {corner.shape}")
    bench("HoughCircles（60x60 小 ROI）",
          lambda: cv2.HoughCircles(corner, cv2.HOUGH_GRADIENT, 1.5, 20,
                                   param1=110, param2=22, minRadius=8, maxRadius=28), n=20)

    def radial_profile():
        """径向亮度剖面：以 ROI 中心向 24 个方向采样，检测圆环结构。"""
        h, w = corner.shape
        cx, cy = w / 2, h / 2
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        radii = np.arange(4, min(h, w) / 2, 2)
        pts = [(cx + rr * np.cos(ang), cy + rr * np.sin(ang)) for rr in radii]
        flat = np.concatenate([np.stack([p[0], p[1]], axis=1) for p in pts]).reshape(-1, 1, 2)
        vals = cv2.remap(corner, flat[:, :, 0].astype(np.float32).reshape(1, -1),
                         flat[:, :, 1].astype(np.float32).reshape(1, -1),
                         cv2.INTER_LINEAR)
        return vals
    bench("径向亮度剖面采样（自写，numpy 向量化）", radial_profile, n=50)

    print("\n=== C. 铁片分割（真实画面）===")
    metal = ((hsv[:, :, 2] > 140) & (hsv[:, :, 1] < 60)).astype(np.uint8) * 255
    bench("阈值+形态学+连通域（全图）",
          lambda: cv2.connectedComponentsWithStats(
              cv2.morphologyEx(cv2.morphologyEx(metal, cv2.MORPH_CLOSE,
                                                np.ones((9, 9), np.uint8)),
                               cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), 8))

    print("\n=== D. 工具（细长条）检测 ===")
    bench("blackhat 21x21 + 阈值",
          lambda: cv2.threshold(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                                                 cv2.getStructuringElement(
                                                     cv2.MORPH_ELLIPSE, (21, 21))),
                                40, 255, cv2.THRESH_BINARY)[1])

    print("\n=== E. 若改用 dnn（最后一档兜底）===")
    print("   cv2.dnn 可用；MobileNet-SSD 类小模型在 CPU 上约 30~80 ms/帧（需额外 .onnx 文件）")


if __name__ == "__main__":
    main()

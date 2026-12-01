"""完整梳理可用能力（含兜底方案的候选），并实测关键算子耗时。"""
import time

import cv2
import numpy as np

groups = {
    "几何/跟踪（当前已用）": [
        "calcOpticalFlowPyrLK", "estimateAffinePartial2D", "findHomography",
        "getPerspectiveTransform", "warpPerspective", "warpAffine",
        "phaseCorrelate", "calcOpticalFlowFarneback", "ORB_create", "BFMatcher",
    ],
    "分割/形态（当前已用）": [
        "inRange", "morphologyEx", "threshold", "connectedComponentsWithStats",
        "createBackgroundSubtractorMOG2", "createBackgroundSubtractorKNN",
        "dilate", "erode", "bitwise_and", "cvtColor",
    ],
    "新增拟用": [
        "kmeans", "fitLine", "HoughCircles", "pointPolygonTest", "PCACompute",
        "minAreaRect", "fitEllipse", "matchTemplate", "calcHist",
        "SimpleBlobDetector_create", "createCLAHE", "grabCut", "boundingRect",
        "contourArea", "approxPolyDP", "convexHull", "isContourConvex",
    ],
    "兜底方案候选（手部检测）": [
        "HOGDescriptor", "ml", "dnn", "TrackerCSRT_create", "TrackerKCF_create",
        "CamShift", "SIFT_create", "AKAZE_create", "goodFeaturesToTrack",
        "calcOpticalFlowPyrLK",
    ],
}

print("=== 能力清单（按当前安装的 OpenCV 5.0.0 实际检查）===")
missing = []
for group, names in groups.items():
    print(f"\n[{group}]")
    for n in names:
        ok = hasattr(cv2, n)
        print(f"   {'OK  ' if ok else '缺失'}  cv2.{n}")
        if not ok:
            missing.append(n)

print("\n缺失项：", missing)

print("\n=== 关键算子实测耗时（1300x430 矫正图 / 1080p，CPU）===")
rect = np.random.randint(0, 255, (430, 1300, 3), dtype=np.uint8)
gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)


def bench(label, fn, n=50):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    print(f"   {label:<44s} {(time.perf_counter() - t0) / n * 1000:6.2f} ms")


bench("inRange（颜色掩膜）", lambda: cv2.inRange(hsv, (0, 40, 110), (25, 150, 255)))
bench("morphologyEx OPEN 7x7", lambda: cv2.morphologyEx(
    cv2.inRange(hsv, (0, 40, 110), (25, 150, 255)), cv2.MORPH_OPEN,
    np.ones((7, 7), np.uint8)))
bench("connectedComponentsWithStats", lambda: cv2.connectedComponentsWithStats(
    cv2.inRange(hsv, (0, 40, 110), (25, 150, 255)), 8))
bench("kmeans(64x1, k=2)", lambda: cv2.kmeans(np.random.rand(64, 1).astype(np.float32),
                                              2, None,
                                              (cv2.TERM_CRITERIA_EPS, 20, 0.2), 5,
                                              cv2.KMEANS_PP_CENTERS))
bench("HoughCircles(1300x430)", lambda: cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT,
                                                         1.5, 40, param1=120, param2=30,
                                                         minRadius=8, maxRadius=30), n=10)
bench("matchTemplate 64x128 on 1300x430", lambda: cv2.matchTemplate(
    gray, gray[100:228, 200:264], cv2.TM_CCOEFF_NORMED), n=20)
bench("CALC_HIST + pointPolygonTest x64", lambda: [
    cv2.pointPolygonTest(np.array([[0, 0], [100, 0], [100, 100], [0, 100]]),
                         (float(i), float(i)), False) for i in range(64)], n=20)

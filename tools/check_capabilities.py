"""核对优化方案所需 OpenCV 能力是否都在当前环境可用（确保“零新依赖”成立）。"""
import cv2
import numpy as np

checks = {
    "calcOpticalFlowPyrLK（光流）": lambda: cv2.calcOpticalFlowPyrLK,
    "estimateAffinePartial2D（相似变换RANSAC）": lambda: cv2.estimateAffinePartial2D,
    "ORB/findHomography（重定位）": lambda: (cv2.ORB_create, cv2.findHomography),
    "getPerspectiveTransform/warpPerspective（透视矫正）": lambda: (
        cv2.getPerspectiveTransform, cv2.warpPerspective),
    "createBackgroundSubtractorMOG2（背景建模）": lambda: cv2.createBackgroundSubtractorMOG2,
    "morphologyEx/BLACKHAT（细黑线提取）": lambda: cv2.morphologyEx,
    "connectedComponentsWithStats（连通域）": lambda: cv2.connectedComponentsWithStats,
    "kmeans（1维聚类：铁片宽/长分类）": lambda: cv2.kmeans,
    "fitLine（工具轴线）": lambda: cv2.fitLine,
    "HoughCircles（螺丝头圆检测）": lambda: cv2.HoughCircles,
    "pointPolygonTest（物体-区域接触）": lambda: cv2.pointPolygonTest,
    "PCACompute（区域主轴，扫掠轨迹投影）": lambda: cv2.PCACompute,
    "fitEllipse / minAreaRect（形状）": lambda: (cv2.fitEllipse, cv2.minAreaRect),
    "inRange + bitwise_and（颜色掩膜）": lambda: (cv2.inRange, cv2.bitwise_and),
    "matchTemplate（可选：模板校验）": lambda: cv2.matchTemplate,
    "HOGDescriptor（手部兜底方案的特征）": lambda: cv2.HOGDescriptor,
    "ml.SVM_create（手部兜底的分类器）": lambda: cv2.ml.SVM_create,
    "cvtColor(COLOR_BGR2LAB)（Lab 色差）": lambda: cv2.cvtColor,
}

ok = True
for name, get in checks.items():
    try:
        get()
        print(f"  [OK]   {name}")
    except AttributeError as exc:
        ok = False
        print(f"  [缺失] {name}  ->  {exc}")

print(f"\nOpenCV {cv2.__version__}   numpy {np.__version__}")
print("结论：", "方案所需能力全部可用，无需安装任何新包" if ok else "存在缺失项，需调整方案")

# 顺手做一个小实测：HOG 单窗口耗时（评估兜底方案代价）
hog = cv2.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9)
img = np.random.randint(0, 255, (128, 64, 3), dtype=np.uint8)
hog.compute(img)
import time
t0 = time.perf_counter()
for _ in range(30):
    hog.compute(img)
dt = (time.perf_counter() - t0) / 30 * 1000
print(f"HOG 单窗口(64x128)计算耗时：{dt:.2f} ms  → 每帧扫 4 个候选区约 {dt * 4:.1f} ms")

svm = cv2.ml.SVM_create()
svm.setKernel(cv2.ml.SVM_LINEAR)
svm.setType(cv2.ml.SVM_C_SVC)
print("SVM 创建成功，可用于手部/非手部二分类兜底方案")

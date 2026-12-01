"""确认 OpenCV 估计函数的方向约定（from->to 还是 to->from）。

用已知变换验证：src 四个点，dst = 2*src + (100,100)；
若返回矩阵满足 dst ≈ M·src，则 M 的缩放应为 2、平移为 (100,100)。
"""
import cv2
import numpy as np

src = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
dst = src * 2.0 + np.array([100, 100], np.float32)

A, inl = cv2.estimateAffinePartial2D(src, dst)
print("estimateAffinePartial2D(src, dst) =")
print(np.round(A, 3))
s = np.hypot(A[0, 0], A[1, 0])
print(f"  -> 缩放 {s:.3f}，平移 ({A[0, 2]:.1f}, {A[1, 2]:.1f})")
print("  期望若语义为 src->dst：缩放 2.000，平移 (100.0, 100.0)")
print("  期望若语义为 dst->src：缩放 0.500，平移 (-50.0, -50.0)")

M = cv2.getAffineTransform(src, dst)
print("\ngetAffineTransform(src, dst)（文档明确是 src->dst）=")
print(np.round(M, 3))

H, _ = cv2.findHomography(src, dst)
print("\nfindHomography(src, dst) =")
print(np.round(H, 3))

# 同时也验证 estimateAffine2D
A2, _ = cv2.estimateAffine2D(src, dst)
print("\nestimateAffine2D(src, dst) =")
print(np.round(A2, 3))

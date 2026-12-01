"""用极简像素实验确定 cv2.warpAffine 的方向语义。

做法：造 10x10 图，在 (2,2) 放一个亮点；用 M=[[2,0,0],[0,2,0]] 变换；
若语义为 dst(x)=src(M·x)（即 M 是 目标->源），亮点应出现在 dst 的 (1,1)（内容被放大 2 倍）。
若语义为 dst = M·src（源->目标），亮点应出现在 (4,4)。
"""
import cv2
import numpy as np

img = np.zeros((10, 10), np.uint8)
img[2, 2] = 255
M = np.array([[2.0, 0, 0], [0, 2.0, 0]])

out = cv2.warpAffine(img, M, (10, 10), flags=cv2.INTER_NEAREST)
ys, xs = np.where(out > 0)
print("M=[[2,0,0],[0,2,0]] 时亮点落在:", list(zip(xs.tolist(), ys.tolist())))
print("若为 (1,1) -> warpAffine 的 M 是『目标坐标->源坐标』（内容被放大 2 倍）")
print("若为 (4,4) -> warpAffine 的 M 是『源坐标->目标坐标』（内容被缩小 2 倍）")

# 再看平移：M=[[1,0,3],[0,1,0]] 即向右移
M2 = np.array([[1.0, 0, 3], [0, 1.0, 0]])
out2 = cv2.warpAffine(img, M2, (10, 10), flags=cv2.INTER_NEAREST)
ys2, xs2 = np.where(out2 > 0)
print("\nM=[[1,0,3],[0,1,0]] 时亮点落在:", list(zip(xs2.tolist(), ys2.tolist())))
print("若为 (-1,2) -> 内容向右移（与 M 的平移同号）；若为 (5,2) -> 内容向左移")

"""分析工件区域的纵向剖面，定位“焊盘行 / 黄色 FPC 条 / 电芯蓝色侧壁”的 y 范围，
以及每一焊盘行内的横向周期（焊盘间距）。"""
import sys

import cv2
import numpy as np

PLATE = sys.argv[1] if len(sys.argv) > 1 else "frames/stable/plate_t26.4_s1.jpg"
X0, X1 = (int(v) for v in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["200", "1700"]))


def main() -> None:
    img = cv2.imread(PLATE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    strip = slice(None), slice(X0, X1)

    g = gray[strip].astype(np.float32)
    sat = hsv[strip][:, :, 1].astype(np.float32)
    val = hsv[strip][:, :, 2].astype(np.float32)
    sob = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))

    print("y    亮度  饱和   纵向边缘能量   说明")
    rows = []
    for y in range(0, gray.shape[0], 10):
        r = slice(y, y + 10)
        rows.append((y, g[r].mean(), sat[r].mean(), sob[r].mean()))
    for y, b, s, e in rows:
        bar = "#" * int(min(60, e / 4))
        print(f"{y:5d} {b:6.1f} {s:6.1f} {e:8.1f}  {bar}")

    # 黄色 FPC 条：高饱和度 + 色相在黄区
    yellow = ((hsv[:, :, 0] > 15) & (hsv[:, :, 0] < 35) & (hsv[:, :, 1] > 90)).astype(np.uint8)
    prof_y = yellow[:, X0:X1].mean(axis=1)
    print("\n黄色像素占比 > 0.25 的 y 区间（FPC 条带）:")
    in_y = False
    for y in range(len(prof_y)):
        if prof_y[y] > 0.25 and not in_y:
            start = y
            in_y = True
        elif prof_y[y] <= 0.25 and in_y:
            print(f"  y {start} ~ {y - 1}  (高度 {y - start})")
            in_y = False
    if in_y:
        print(f"  y {start} ~ {len(prof_y) - 1}")

    # 蓝色电芯侧壁
    blue = ((hsv[:, :, 0] > 100) & (hsv[:, :, 0] < 140) & (hsv[:, :, 1] > 60)).astype(np.uint8)
    prof_b = blue[:, X0:X1].mean(axis=1)
    mask_b = prof_b > 0.2
    if mask_b.any():
        idx = np.where(mask_b)[0]
        print(f"\n蓝色侧壁 y 区间: {idx.min()} ~ {idx.max()}")


if __name__ == "__main__":
    main()

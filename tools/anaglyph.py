"""把两个时刻的画面合成为红/绿双色叠加图：静止区域呈灰黄，位移区域出现红/绿边缘。
用于直观判断机位与工件是否固定。
"""
import os
import sys
import cv2
import numpy as np

VIDEO = "参考视频.mp4"
OUT_DIR = "frames/align"


def main() -> None:
    a_t, b_t = float(sys.argv[1]), float(sys.argv[2])
    os.makedirs(OUT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO)
    frames = {}
    for t in (a_t, b_t):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, f = cap.read()
        frames[t] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    cap.release()
    a, b = frames[a_t], frames[b_t]
    out = np.zeros((*a.shape, 3), np.uint8)
    out[..., 2] = a  # 红 = 前一时刻
    out[..., 1] = b  # 绿 = 后一时刻
    path = os.path.join(OUT_DIR, f"anaglyph_{a_t:.1f}_{b_t:.1f}.jpg")
    cv2.imwrite(path, out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"写入 {path}")
    # 同时给出差异强度
    diff = cv2.absdiff(a, b)
    print(f"平均绝对差: {diff.mean():.2f}  显著差异像素占比: {(diff > 30).mean() * 100:.2f}%")


if __name__ == "__main__":
    main()

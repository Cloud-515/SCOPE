"""采样手套（手部）与各类背景物体的颜色特征，评估“颜色分割手部”的可行性。

输出每个采样区域的 HSV/Lab 统计，并给出用简单阈值分离手套的混淆情况。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VIDEO = "参考视频.mp4"
# (时间秒, 标签, x, y, w, h) —— 1920x1080 原图坐标（人工在这些位置确认过有对应物体）
SAMPLES = [
    (45.0, "右手套", 1010, 350, 70, 60),
    (45.0, "左手套", 880, 300, 50, 50),
    (26.4, "左手套", 250, 110, 60, 50),
    (26.4, "右手套(持笔)", 1290, 380, 60, 60),
    (8.0, "双手套", 700, 80, 80, 60),
    (45.0, "银色焊盘", 700, 500, 60, 50),
    (45.0, "黄色FPC", 900, 620, 80, 40),
    (45.0, "黑色塑料", 700, 380, 60, 30),
    (45.0, "蓝色电芯", 700, 900, 80, 60),
    (45.0, "白色支架", 150, 560, 40, 60),
    (45.0, "背景地面", 900, 60, 100, 60),
    (45.0, "背景机架", 1600, 200, 80, 80),
    (45.0, "工具/笔", 1120, 330, 30, 30),
]


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    cache = {}
    print(f"{'标签':<14}{'时间':>6} | HSV(H中位 S中位 V中位) | Lab(a*中位 b*中位) | "
          f"BGR中位          | 备注")
    for t, label, x, y, w, h in SAMPLES:
        if t not in cache:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, f = cap.read()
            cache[t] = f if ok else None
        f = cache[t]
        if f is None:
            continue
        patch = f[y:y + h, x:x + w]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
        bgr = patch.reshape(-1, 3)
        H = np.median(hsv[:, :, 0])
        S = np.median(hsv[:, :, 1])
        V = np.median(hsv[:, :, 2])
        a = np.median(lab[:, :, 1].astype(np.int16)) - 128
        bb = np.median(lab[:, :, 2].astype(np.int16)) - 128
        med = np.median(bgr.reshape(-1, 3), axis=0)
        note = ""
        if a > 4 and S > 40:
            note = "偏红/粉 -> 可能判为手套"
        print(f"{label:<14}{t:>6.1f} | H{H:5.0f} S{S:5.0f} V{V:5.0f}      | "
              f"a{a:+5.0f} b{bb:+5.0f}          | "
              f"B{med[0]:5.0f} G{med[1]:5.0f} R{med[2]:5.0f} | {note}")
    cap.release()


if __name__ == "__main__":
    main()

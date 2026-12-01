"""核对 5 个工步涉及的关键物体在本视频里是否可被传统 CV 定位。

重点验证：
A. 吸尘器"涂抹器"末端（深色圆形/扁平吸头）—— 步骤5 需要以它为中心刷热力
B. 塑料尺 / 工具末端 —— 步骤3 需要定位"肢体前端最远处"
C. 螺丝孔位（有螺丝 vs 已拆）—— 步骤1 的判别特征
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VIDEO = "参考视频.mp4"
OUT = "frames/objects_probe"

# (时间, 标签, 裁剪框 x,y,w,h)
CROPS = [
    (78.0, "吸尘器整体", 1100, 60, 800, 560),
    (84.0, "吸尘器整体2", 1000, 80, 900, 560),
    (66.0, "吸尘器末端", 900, 300, 600, 400),
    (18.0, "手/工具-长边", 600, 200, 700, 400),
    (12.0, "手/工具-长边2", 200, 150, 700, 400),
    (30.0, "角位-螺丝区域", 100, 300, 400, 300),
]


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO)
    for t, label, x, y, w, h in CROPS:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, f = cap.read()
        if not ok:
            continue
        p = f[y:y + h, x:x + w]
        p = cv2.resize(p, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
        path = os.path.join(OUT, f"t{t:04.1f}_{label}.jpg")
        cv2.imwrite(path, p, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

        # 同时给出该裁剪区内的"深色块"统计（涂抹器通常是深色/黑色）
        hsv = cv2.cvtColor(f[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
        dark = (hsv[:, :, 2] < 90).mean()
        gray = cv2.cvtColor(f[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        print(f"t={t:5.1f}s {label:<14} 深色块占比={dark * 100:5.1f}%  "
              f"灰度中位={np.median(gray):5.0f}  已存 {path}")
    cap.release()


if __name__ == "__main__":
    main()

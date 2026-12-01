"""对指定帧的若干矩形区域打印 HSV / BGR 统计，用于确定颜色阈值。"""
import cv2
import numpy as np

VIDEO = "参考视频.mp4"
# (时间秒, 标签, x, y, w, h)  —— 坐标为 1920x1080 原图坐标
SAMPLES = [
    (50.0, "绿料箱", 120, 240, 60, 60),
    (50.0, "底部绿条", 820, 930, 80, 20),
    (50.0, "左侧绿块", 250, 590, 40, 40),
    (26.4, "底部绿条", 500, 930, 100, 30),
    (26.4, "顶部黑边", 800, 360, 100, 20),
    (26.4, "银色焊盘", 640, 620, 60, 60),
    (26.4, "黄色FPC", 900, 660, 100, 40),
    (26.4, "蓝色电芯", 800, 900, 100, 60),
    (50.0, "蓝色电芯", 800, 900, 100, 60),
]


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    cache = {}
    for t, label, x, y, w, h in SAMPLES:
        if t not in cache:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, f = cap.read()
            cache[t] = cv2.cvtColor(f, cv2.COLOR_BGR2HSV) if ok else None
            cache[(t, "bgr")] = f if ok else None
        hsv = cache[t]
        bgr = cache[(t, "bgr")]
        patch = hsv[y:y + h, x:x + w].reshape(-1, 3)
        pb = bgr[y:y + h, x:x + w].reshape(-1, 3)
        hh = patch[:, 0].astype(np.float32)
        # 色相存在环绕，简单处理：取中位数即可（这些目标色相都不跨越 0/180 边界）
        print(f"t={t:5.1f} {label:8s} H_med={np.median(hh):6.1f} "
              f"H_p10={np.percentile(hh, 10):6.1f} H_p90={np.percentile(hh, 90):6.1f} "
              f"S_med={np.median(patch[:, 1]):6.1f} V_med={np.median(patch[:, 2]):6.1f} "
              f"BGR_med={np.median(pb[:, 0]):5.0f},{np.median(pb[:, 1]):5.0f},{np.median(pb[:, 2]):5.0f}")
    cap.release()


if __name__ == "__main__":
    main()

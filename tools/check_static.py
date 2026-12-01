"""验证视频是否为固定机位：对若干静止区域做多帧相位相关，估计全局平移量随时间的变化。

区域选择原则：尽量避开工人活动区（手/身体），选取机械结构、传送线等静止背景。
"""
import cv2
import numpy as np

VIDEO = "参考视频.mp4"
REGIONS = {
    "底部传送线": (0, 950, 1920, 130),
    "左侧机架": (0, 300, 120, 500),
    "顶部背景": (600, 0, 700, 180),
    "工件中段": (400, 500, 700, 250),
}


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    times = [6, 12, 20, 30, 40, 50, 60, 70, 80, 88]
    grays = {}
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        grays[t] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cap.release()

    ref_t = times[0]
    ref = grays[ref_t]
    print(f"参考帧 t={ref_t}s，各区域相对参考帧的平移估计 (dx, dy)：\n")
    header = "区域".ljust(12) + "".join(f"{t:>12d}" for t in times[1:])
    print(header)
    for name, (x, y, w, h) in REGIONS.items():
        line = name.ljust(10)
        a = ref[y:y + h, x:x + w].astype(np.float32)
        win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
        for t in times[1:]:
            b = grays[t][y:y + h, x:x + w].astype(np.float32)
            (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
            line += f"{dx:6.1f},{dy:5.1f}"
        print(line)


if __name__ == "__main__":
    main()

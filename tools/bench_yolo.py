"""实测 YOLO（ultralytics）在本机的真实推理速度与检出内容。

用于回答"换 YOLO 是否更快/更合适"——用实测数字，而不是纸面估算。
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VIDEO = "参考视频.mp4"
SIZES = [320, 416, 640]
TIMES = [8.0, 26.4, 45.0, 75.0]


def grab_frames():
    cap = cv2.VideoCapture(VIDEO)
    frames = []
    for t in TIMES:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, f = cap.read()
        if ok:
            frames.append((t, f))
    cap.release()
    return frames


def main() -> None:
    from ultralytics import YOLO

    print("加载 yolov8n 预训练权重（首次会自动下载约 6 MB）…")
    t0 = time.perf_counter()
    model = YOLO("yolov8n.pt")
    print(f"  加载耗时 {time.perf_counter() - t0:.1f} s")
    names = model.names
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    print(f"  推理设备: {device}\n")

    frames = grab_frames()
    print(f"测试帧数 {len(frames)}（来自 {TIMES}）\n")

    print(f"{'设备':>6} {'imgsz':>6} {'平均ms/帧':>10} {'最小':>7} {'最大':>7} "
          f"{'等效FPS上限':>11} | 检出类别")
    for dev in (device, "cpu"):
        for imgsz in SIZES:
            times = []
            labels = set()
            for t, f in frames:
                model.predict(f, imgsz=imgsz, device=dev, verbose=False, conf=0.25)
                t1 = time.perf_counter()
                r = model.predict(f, imgsz=imgsz, device=dev, verbose=False, conf=0.25)
                times.append((time.perf_counter() - t1) * 1000)
                for b in r[0].boxes:
                    labels.add(names[int(b.cls[0])])
            arr = np.array(times)
            print(f"{dev:>6} {imgsz:>6} {arr.mean():>10.1f} {arr.min():>7.1f} {arr.max():>7.1f} "
                  f"{1000 / arr.mean():>11.1f} | {sorted(labels) if labels else '（无检出）'}")

    print("\n=== 关键对照 ===")
    print("当前纯 OpenCV 方案：整条流水线 84 ms/帧（11.9 FPS），其中"
          "手部颜色检测折算约 1.5 ms。")
    print("说明：COCO 预训练模型只有 person 类，没有 hand / 焊盘 / 螺丝 / 尺子 类，")
    print("      要检测这些需要自行标注数据并训练（或找现成单类 hand 模型）。")


if __name__ == "__main__":
    main()

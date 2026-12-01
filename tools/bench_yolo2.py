"""YOLO 稳态性能复测：预热后多次迭代，覆盖 GPU 半精度、CPU、以及"只推理作业区裁剪"三种实际用法。"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VIDEO = "参考视频.mp4"
TIMES = [8.0, 26.4, 45.0, 75.0]
WARMUP = 4
ITERS = 12


def grab_frames():
    cap = cv2.VideoCapture(VIDEO)
    out = []
    for t in TIMES:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, f = cap.read()
        if ok:
            out.append((t, f))
    cap.release()
    return out


def bench(model, frames, **kw):
    for _ in range(WARMUP):
        for _t, f in frames:
            model.predict(f, verbose=False, **kw)
    times = []
    for _ in range(ITERS // len(frames) + 1):
        for _t, f in frames:
            t0 = time.perf_counter()
            model.predict(f, verbose=False, **kw)
            times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times)
    return arr.mean(), arr.min(), np.median(arr)


def main() -> None:
    from ultralytics import YOLO
    import torch

    model = YOLO("yolov8n.pt")
    frames = grab_frames()
    has_gpu = torch.cuda.is_available()
    print(f"设备: {'cuda' if has_gpu else 'cpu'}  帧数 {len(frames)}  预热 {WARMUP}  迭代 {ITERS}\n")

    print(f"{'场景':<38}{'均值ms':>8}{'最小ms':>8}{'中位ms':>8}{'等效FPS':>9}")
    rows = []

    if has_gpu:
        for imgsz in (416, 640):
            m, lo, med = bench(model, frames, imgsz=imgsz, device="cuda", half=True)
            rows.append((f"GPU 半精度 imgsz={imgsz}（全图）", m, lo, med))
    for imgsz in (320, 416, 640):
        m, lo, med = bench(model, frames, imgsz=imgsz, device="cpu")
        rows.append((f"CPU imgsz={imgsz}（全图）", m, lo, med))

    # 实际用法：只推理工件作业区（裁剪后再缩放），分辨率利用率更高
    crops = []
    for t, f in frames:
        crops.append((t, f[240:800, 100:1800]))      # 工件区域裁剪
    if has_gpu:
        m, lo, med = bench(model, crops, imgsz=640, device="cuda", half=True)
        rows.append(("GPU 半精度 imgsz=640（工件区裁剪）", m, lo, med))
    m, lo, med = bench(model, crops, imgsz=416, device="cpu")
    rows.append(("CPU imgsz=416（工件区裁剪）", m, lo, med))

    for name, m, lo, med in rows:
        print(f"{name:<38}{m:>8.1f}{lo:>8.1f}{med:>8.1f}{1000 / m:>9.1f}")

    print("\n=== 与当前纯 OpenCV 方案对比 ===")
    print("当前整条流水线（含解码/跟踪/HUD/mp4v 编码）：84 ms/帧 = 11.9 FPS")
    print("其中物体检测层（颜色手部）仅 1.5 ms；几何/证据层 6~9 ms。")


if __name__ == "__main__":
    main()

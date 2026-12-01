"""确认是否存在可用 GPU、真实 CPU 算力、以及是否已有 ultralytics/YOLO 环境。

这三点直接决定“换 YOLO 是否可行”的结论。
"""
import os
import time

import numpy as np

print("=== A. GPU 是否存在 ===")
try:
    import torch
    print("torch:", torch.__version__)
    print("CUDA 可用:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU 数量:", torch.cuda.device_count())
        print("GPU 型号:", torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        print(f"显存: {props.total_memory / 2**30:.1f} GB  算力: sm_{props.major}{props.minor}")
    else:
        print("（torch 是 CUDA 版但当前机器无可用 GPU，将按 CPU 评估）")
except Exception as exc:      # noqa: BLE001
    print("torch 不可用:", exc)

print("\n=== B. CPU 真实算力（numpy/BLAS，多线程）===")
a = np.random.rand(1024, 1024).astype(np.float32)
b = np.random.rand(1024, 1024).astype(np.float32)
np.dot(a, b)
n = 40
t0 = time.perf_counter()
for _ in range(n):
    np.dot(a, b)
dt = (time.perf_counter() - t0) / n * 1000
gflops = (2 * 1024 ** 3) / (dt / 1000) / 1e9
print(f"1024³ 矩阵乘: {dt:.1f} ms → {gflops:.1f} GFLOP/s")
for name, cost in (("YOLOv5n", 4.5), ("YOLOv8n", 8.7), ("YOLOv8s", 28.6)):
    print(f"  {name:8s} 约 {cost:5.1f} GFLOPs → 理论下限 {cost / gflops * 1000:6.1f} ms/帧")

print("\n=== C. 环境与可用模型 ===")
for mod in ("ultralytics", "torchvision", "openvino", "onnx"):
    try:
        m = __import__(mod)
        print(f"  [有] {mod} {getattr(m, '__version__', '')}")
    except Exception:         # noqa: BLE001
        print(f"  [无] {mod}")

print("\n=== D. 结论速览 ===")
try:
    import torch
    gpu = torch.cuda.is_available()
except Exception:             # noqa: BLE001
    gpu = False
print(f"  GPU: {'有' if gpu else '无'}")
print(f"  CPU 算力: {gflops:.1f} GFLOP/s（12 逻辑核）")
print("  若走 CPU 推理，一个 nano 级检测模型约需 "
      f"{8.7 / gflops * 1000:.0f} ms/帧（理论下限，实测通常高 30~80%）")

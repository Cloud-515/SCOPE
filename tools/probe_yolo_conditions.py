"""评估"引入 YOLO 类模型"的现实条件（精简版：不递归扫描整个磁盘）。"""
import os
import platform
import shutil
import socket
import subprocess
import sys
import time

print("=== 1. 硬件/系统 ===")
print("Python:", sys.version.split()[0], platform.machine(), "| 逻辑核数:", os.cpu_count())
try:
    out = subprocess.run(["wmic", "cpu", "get", "Name,NumberOfCores,MaxClockSpeed"],
                         capture_output=True, text=True, timeout=20)
    for line in out.stdout.splitlines():
        if line.strip() and "Name" not in line:
            print("  CPU:", " ".join(line.split()))
except Exception as exc:      # noqa: BLE001
    print("  取 CPU 信息失败:", exc)

print("\n=== 2. 可用推理运行时 ===")
for mod in ("onnxruntime", "torch", "tensorflow", "openvino"):
    try:
        m = __import__(mod)
        print(f"  [有] {mod} {getattr(m, '__version__', '')}")
    except Exception:         # noqa: BLE001
        print(f"  [无] {mod}")
import cv2
print(f"  [有] cv2.dnn（OpenCV {cv2.__version__} 自带 DNN 推理）")

print("\n=== 3. 本机已有模型文件（仅扫描常用目录，不全盘递归）===")
cands = []
for root in (".", os.path.join(os.path.expanduser("~"), "Downloads"),
             os.path.join(os.path.expanduser("~"), ".cache")):
    if not os.path.isdir(root):
        continue
    for dirpath, _dirs, files in os.walk(root):
        if dirpath.count(os.sep) - root.count(os.sep) > 3:
            _dirs[:] = []
            continue
        for f in files:
            if f.lower().endswith((".onnx", ".pt", ".pth", ".weights", ".tflite")):
                cands.append(os.path.join(dirpath, f))
        if len(cands) > 20:
            break
print("  找到:", cands[:8] if cands else "无")

print("\n=== 4. 网络可达性（能否拉取预训练模型 / 安装 onnxruntime）===")
for host in ("github.com", "huggingface.co", "pypi.org"):
    try:
        t0 = time.perf_counter()
        with socket.create_connection((host, 443), timeout=6):
            print(f"  [可达] {host}  ({(time.perf_counter() - t0) * 1000:.0f} ms)")
    except Exception as exc:  # noqa: BLE001
        print(f"  [不可达] {host}  {type(exc).__name__}")

print("\n=== 5. 安装能力 ===")
print("  pip:", shutil.which("pip") or shutil.which("pip3") or "未找到")

print("\n=== 6. 本机纯 CPU 参考算力（用已有算子粗标定）===")
import numpy as np
a = np.random.rand(1024, 1024).astype(np.float32)
b = np.random.rand(1024, 1024).astype(np.float32)
c = np.zeros((1024, 1024), np.float32)
t0 = time.perf_counter()
n = 60
for _ in range(n):
    cv2.gemm(a, b, 1.0, None, 0.0, c)
dt = (time.perf_counter() - t0) / n * 1000
gflops = (2 * 1024 ** 3) / (dt / 1000) / 1e9
print(f"  1024³ 矩阵乘: {dt:.1f} ms  →  约 {gflops:.1f} GFLOP/s（单/多线程混合）")
print(f"  参考：YOLOv8n 单帧约 8.7 GFLOPs，YOLOv5n 约 4.5 GFLOPs")
print(f"  据此粗估 YOLOv8n 纯 CPU 推理下限 ≈ {8.7 / gflops * 1000:.0f} ms/帧")

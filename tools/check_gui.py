"""确认配置台可用的 GUI 能力（决定是否需要安装新库）。"""
import sys

print("Python:", sys.version.split()[0])

print("\n=== 1. tkinter（Python 标准库 GUI）===")
try:
    import tkinter as tk
    print("  [有] tkinter", tk.TkVersion)
    try:
        root = tk.Tk()
        root.withdraw()
        print("  [可] 能创建窗口（本机存在图形界面）")
        root.destroy()
    except Exception as exc:      # noqa: BLE001
        print(f"  [警告] 创建窗口失败（可能是无显示环境）: {exc}")
except Exception as exc:          # noqa: BLE001
    print(f"  [无] tkinter: {exc}")

print("\n=== 2. PIL.ImageTk（把视频帧显示到 tkinter 画布）===")
try:
    from PIL import Image, ImageTk
    print("  [有] PIL.ImageTk")
except Exception as exc:          # noqa: BLE001
    print(f"  [无] PIL.ImageTk: {exc}")

print("\n=== 3. 其它可选 GUI（仅作参考）===")
for mod in ("PyQt5", "PySide6", "wx"):
    try:
        __import__(mod)
        print(f"  [有] {mod}")
    except Exception:             # noqa: BLE001
        print(f"  [无] {mod}")

print("\n=== 4. 结论 ===")
try:
    import tkinter  # noqa: F401
    from PIL import ImageTk  # noqa: F401
    print("  可用 tkinter + PIL.ImageTk 搭建配置台，无需安装任何新库")
except Exception:                 # noqa: BLE001
    print("  缺少 GUI 能力，可退回纯 OpenCV 窗口方案（cv2.imshow + 鼠标回调）")

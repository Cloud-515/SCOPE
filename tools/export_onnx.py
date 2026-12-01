"""导出 YOLOv8n 为 ONNX（用于验证「模型积木」接口），并打印失败原因。"""
import os
import traceback

try:
    from ultralytics import YOLO
    m = YOLO("yolov8n.pt")
    path = m.export(format="onnx", imgsz=416, opset=12, simplify=True)
    print("导出成功:", path)
    print("文件大小:", round(os.path.getsize(path) / 1024 / 1024, 2), "MB")
except Exception:      # noqa: BLE001
    print("导出失败，原因：")
    traceback.print_exc()
    print("\n若提示缺少 onnx 包：pip install onnx（仅导出时需要，运行时用 cv2.dnn，不需要它）")

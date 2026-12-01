"""列出探针产物并用 ASCII 文件名重新保存（避免 cv2 在非 ASCII 路径上的写入问题）。"""
import os
import shutil

d = "frames/objects_probe"
names = sorted(os.listdir(d))
print("目录内容:", names)
mapping = {
    "吸尘器整体": "vacuum_view",
    "吸尘器整体2": "vacuum_view2",
    "吸尘器末端": "vacuum_tip",
    "手/工具-长边": "hand_edge",
    "手/工具-长边2": "hand_edge2",
    "角位-螺丝区域": "corner_screw",
}
for n in names:
    src = os.path.join(d, n)
    if not os.path.isfile(src):
        continue
    tag = None
    for k, v in mapping.items():
        if k in n:
            tag = v
            break
    if not tag:
        continue
    t = n.split("_")[0]
    dst = os.path.join(d, f"{t}_{tag}.jpg")
    if src != dst:
        shutil.copy(src, dst)
        print(f"  {n}  ->  {os.path.basename(dst)}")

# 补写缺失的那几张（用 ASCII 名重新导出）
import sys
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CROPS = [
    (78.0, "vacuum_view", 1100, 60, 800, 560),
    (84.0, "vacuum_view2", 1000, 80, 900, 560),
    (66.0, "vacuum_tip", 900, 300, 600, 400),
    (18.0, "hand_edge", 600, 200, 700, 400),
    (12.0, "hand_edge2", 200, 150, 700, 400),
]
cap = cv2.VideoCapture("参考视频.mp4")
for t, tag, x, y, w, h in CROPS:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, f = cap.read()
    if not ok:
        continue
    p = cv2.resize(f[y:y + h, x:x + w], None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    path = os.path.join(d, f"t{t:04.1f}_{tag}.jpg")
    ok2 = cv2.imwrite(path, p, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    print(f"  重写 {path} -> {ok2}")
cap.release()
print("\n最终:", sorted(os.listdir(d)))

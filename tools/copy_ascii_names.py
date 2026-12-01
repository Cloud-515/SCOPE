"""把中文名输出文件复制成 ASCII 名，便于查看（cv2 在中文路径下的老问题）。"""
import os
import shutil

D = "frames/target_display"
PAIRS = {"诊断模式.jpg": "diag_mode.jpg", "门控模式.jpg": "gated_mode.jpg"}
for src, dst in PAIRS.items():
    s, d = os.path.join(D, src), os.path.join(D, dst)
    if os.path.exists(s):
        shutil.copy(s, d)
        print(f"{src} -> {dst}")
print("目录:", sorted(os.listdir(D)))

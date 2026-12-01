"""把目录里的非 ASCII 文件名批量改成 ASCII（cv2 写中文名会变成乱码文件名的老问题）。"""
import os
import shutil

D = "frames/target_display"
files = sorted(os.listdir(D))
print("原始:", files)
k = 0
for f in files:
    if all(ord(c) < 128 for c in f):
        continue
    k += 1
    dst = f"shot{k}.jpg"
    shutil.move(os.path.join(D, f), os.path.join(D, dst))
    print(f"  重命名 {f!r} -> {dst}")
print("之后:", sorted(os.listdir(D)))

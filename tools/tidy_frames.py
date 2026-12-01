"""把 frames/ 下的零散文本产物归入 frames/analysis/，保持目录整洁。"""
import os
import shutil

os.makedirs("frames/analysis", exist_ok=True)
moved = 0
for f in os.listdir("frames"):
    p = os.path.join("frames", f)
    if os.path.isfile(p) and (f.endswith(".txt") or f.endswith(".csv")):
        try:
            shutil.move(p, os.path.join("frames/analysis", f))
            moved += 1
        except PermissionError:
            print(f"  跳过（文件被占用）: {f}")
print(f"已移动 {moved} 个文件到 frames/analysis/")
print("frames/ 顶层剩余:", sorted(os.listdir("frames"))[:40])

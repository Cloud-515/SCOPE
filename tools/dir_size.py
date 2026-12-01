"""统计目录大小。"""
import os
import sys

for root_dir in (sys.argv[1:] or ["frames"]):
    tot = n = 0
    for r, _d, files in os.walk(root_dir):
        for x in files:
            tot += os.path.getsize(os.path.join(r, x))
            n += 1
    print(f"{root_dir}/: {n} 个文件, {tot / 1024 / 1024:.1f} MB")

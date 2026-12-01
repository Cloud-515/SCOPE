"""放宽 rod_tool 的阈值以适配"参考视图里只有一小截杆"的情况，并做最终测量。"""
import ast
import io
import subprocess
import sys

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()
FIX = [
    ('Param("min_pixels", "最少工具像素", "int", 150, 30, 5000, 10),',
     'Param("min_pixels", "最少工具像素", "int", 60, 20, 5000, 10),'),
    ('Param("min_reach", "最短连续触达(px)", "int", 70, 20, 400, 5,',
     'Param("min_reach", "最短连续触达(px)", "int", 45, 15, 400, 5,'),
    ('Param("s_min", "饱和度下限 S", "int", 110, 0, 255, 5),',
     'Param("s_min", "饱和度下限 S", "int", 90, 0, 255, 5),'),
    ('Param("v_min", "亮度下限 V", "int", 140, 0, 255, 5),',
     'Param("v_min", "亮度下限 V", "int", 110, 0, 255, 5),'),
]
for a, b in FIX:
    if a in s:
        s = s.replace(a, b, 1)
        print("已放宽:", a.split(",")[0])
io.open(P, "w", encoding="utf-8").write(s)
ast.parse(io.open(P, encoding="utf-8").read())
print("语法 OK")

r = subprocess.run([sys.executable, "tools/test_rod_target.py"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
print(r.stdout[:1200])
print("STDERR:", (r.stderr or "")[-300:])

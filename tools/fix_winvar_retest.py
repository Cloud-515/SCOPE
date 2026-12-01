"""修正连接生长代码里的变量名，并重跑诊断。"""
import ast
import io
import subprocess
import sys

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()
OLD = """            b_, g_, r_ = cv2.split(win_bgr.astype(np.int16))"""
NEW = """            b_, g_, r_ = cv2.split(win.astype(np.int16))"""
if OLD in s:
    s = s.replace(OLD, NEW, 1)
    io.open(P, "w", encoding="utf-8").write(s)
    print("已修正变量名")
else:
    print("目标串未找到（可能已修）")
ast.parse(io.open(P, encoding="utf-8").read())
print("语法 OK")

r = subprocess.run([sys.executable, "tools/test_target_display.py"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
print(r.stdout[:900])
print("STDERR:", (r.stderr or "")[-400:])

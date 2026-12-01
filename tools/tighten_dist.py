"""收紧 max_dist_hand 默认值并重跑诊断视图。"""
import io
import subprocess
import sys

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()
OLD = 'Param("max_dist_hand", "工具像素离手上限(px)", "int", 420, 60, 1200, 20,'
NEW = 'Param("max_dist_hand", "工具像素离手上限(px)", "int", 180, 60, 1200, 20,'
if OLD in s:
    io.open(P, "w", encoding="utf-8").write(s.replace(OLD, NEW, 1))
    print("已收紧 max_dist_hand 到 180")
else:
    print("未找到参数行（可能已改）")

r = subprocess.run([sys.executable, "tools/test_target_display.py"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
print(r.stdout[:1200])
print("STDERR:", (r.stderr or "")[-300:])

"""清理并运行锚点调试脚本。"""
import io
import os
import subprocess
import sys

p = "tools/debug_anchor_match.py"
s = io.open(p, encoding="utf-8").read()
s = s.replace("from tools_unit_scene import make_scene  # noqa: E402  (见下方回退)\n", "")
io.open(p, "w", encoding="utf-8").write(s)
print("已清理 import")

r = subprocess.run([sys.executable, p], capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
print(r.stdout[-2500:])
print("STDERR:", r.stderr[-600:])

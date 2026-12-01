"""检查 main.py 不含 future 导入、且能正常启动。"""
import subprocess
import sys

src = open("main.py", encoding="utf-8").read()
lines = src.splitlines()
bad = [(i + 1, l) for i, l in enumerate(lines) if l.strip().startswith("from __future__")]
print("真正的 future 导入行:", bad)
print("总行数:", len(lines))
print("第 1~20 行:")
for i, l in enumerate(lines[:20], 1):
    print(f"  {i:2d}| {l}")

print("\n--- 试运行 python main.py --limit 2 --stride 30 ---")
p = subprocess.run([sys.executable, "main.py", "--limit", "2", "--stride", "30"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
print("returncode:", p.returncode)
print((p.stdout or "")[-1500:])
print((p.stderr or "")[-800:])

"""修正 probe_rod_tool.py 中 fitLine 投影的写法并重跑。"""
import io
import subprocess
import sys

P = "tools/probe_rod_tool.py"
s = io.open(P, encoding="utf-8").read()
OLD = """        proj = (pts[:, 0, 0] - x1f) * vx + (pts[:, 0, 1] - y1f) * vy
        p_a = np.array([x1f, y1f]) + vx * proj.min() * np.array([1, 0]) * 0 + \\
            np.array([vx, vy]) * proj.min()
        p_b = np.array([x1f, y1f]) + np.array([vx, vy]) * proj.max()"""
NEW = """        P = pts.reshape(-1, 2).astype(np.float32)
        proj = (P[:, 0] - x1f) * vx + (P[:, 1] - y1f) * vy
        p_a = np.array([x1f, y1f]) + np.array([vx, vy]) * float(proj.min())
        p_b = np.array([x1f, y1f]) + np.array([vx, vy]) * float(proj.max())"""
if OLD in s:
    io.open(P, "w", encoding="utf-8").write(s.replace(OLD, NEW))
    print("已修正 fitLine 投影")
else:
    print("未找到目标片段")

r = subprocess.run([sys.executable, P], capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
print(r.stdout)
print("STDERR:", (r.stderr or "")[-400:])

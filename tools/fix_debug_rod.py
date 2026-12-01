"""适配 debug_rod.py 到 _tool_mask 的新返回值（tool, yellow）。"""
import io
import subprocess
import sys

P = "tools/debug_rod.py"
s = io.open(P, encoding="utf-8").read()
OLD = """                tool = rod._tool_mask(win, win_hsv, (hx - x0, hy - y0),
                                      (hb[0] - x0, hb[1] - y0, hbw, hb[3]))"""
NEW = """                tool, yellow_win = rod._tool_mask(win, win_hsv, (hx - x0, hy - y0),
                                                  (hb[0] - x0, hb[1] - y0, hbw, hb[3]))"""
if OLD in s:
    s = s.replace(OLD, NEW)
    print("已改 _tool_mask 调用")
OLD2 = """                print(f"  窗口 {win.shape[1]}x{win.shape[0]}  黄色像素 {int((yellow > 0).sum())}  "
                      f"深色像素 {int((dark > 0).sum())}  工具掩膜 {int((tool > 0).sum())}")"""
NEW2 = """                print(f"  窗口 {win.shape[1]}x{win.shape[0]}  黄色像素 {int((yellow_win > 0).sum())}  "
                      f"深色像素 {int((dark > 0).sum())}  工具掩膜 {int((tool > 0).sum())}")"""
if OLD2 in s:
    s = s.replace(OLD2, NEW2)
    print("已改打印")
io.open(P, "w", encoding="utf-8").write(s)

r = subprocess.run([sys.executable, P], capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
print(r.stdout)
print("STDERR:", (r.stderr or "")[-300:])

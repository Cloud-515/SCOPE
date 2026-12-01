"""让测试脚本像运行时一样注入作业区（否则工件区排除逻辑不生效）。"""
import io
import subprocess
import sys

P = "tools/test_rod_target.py"
s = io.open(P, encoding="utf-8").read()
OLD = """    hand = make_target("hand")
    rod = make_target("rod_tool")"""
NEW = """    hand = make_target("hand")
    rod = make_target("rod_tool")
    # 与运行时一致：注入作业区（参考视图坐标），供"排除工件平面内像素"使用
    board_view = [[float(x) * 0.5, float(y) * 0.5] for x, y in roi.board_quad]
    rod.set_work_area(board_view)"""
if OLD in s:
    io.open(P, "w", encoding="utf-8").write(s.replace(OLD, NEW))
    print("已注入作业区")
else:
    print("未找到目标片段")

r = subprocess.run([sys.executable, P], capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
print(r.stdout)
print("STDERR:", (r.stderr or "")[-300:])

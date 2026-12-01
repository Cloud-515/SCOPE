"""修正射线扫描：先向外找第一个命中，再要求连续（手部排除会吃掉靠近手的杆像素）。"""
import ast
import io

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()

OLD = """                reach, hits, total = 0, 0, 0
                for r in range(10, rmax, step):
                    xx = int(round(hl[0] + dx_ * r))
                    yy = int(round(hl[1] + dy_ * r))
                    if not (0 <= xx < wid and 0 <= yy < hgt):
                        break
                    total += 1
                    if tool_d[yy, xx] > 0:
                        hits += 1
                        reach = r
                    elif total - hits > 2:      # 连续中断即停止（机架与手之间有断开）
                        break
                if total < 3:
                    continue"""

NEW = """                # 阶段1：向外找第一个命中（手部排除会吃掉靠近手的杆像素）
                # 阶段2：从第一个命中起要求连续，中断即停（机架与手之间有断开）
                started = False
                reach, hits, total, miss_run = 0, 0, 0, 0
                for r in range(6, rmax, step):
                    xx = int(round(hl[0] + dx_ * r))
                    yy = int(round(hl[1] + dy_ * r))
                    if not (0 <= xx < wid and 0 <= yy < hgt):
                        break
                    if tool_d[yy, xx] > 0:
                        started = True
                        hits += 1
                        total += 1
                        reach = r
                        miss_run = 0
                    elif not started:
                        continue               # 还在找工具，允许空白
                    else:
                        total += 1
                        miss_run += 1
                        if miss_run > 2:
                            break
                if total < 3:
                    continue"""

if OLD in s:
    io.open(P, "w", encoding="utf-8").write(s.replace(OLD, NEW, 1))
    print("已修正射线扫描的两阶段逻辑")
else:
    print("未找到目标片段")

try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")

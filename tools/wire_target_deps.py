"""让 StudioRuntime 按依赖顺序执行目标定位，并把上游结果传给下游。

RodToolTarget 需要 HandTarget 的输出（depends = "hand"），因此运行时必须：
1. 拓扑排序（这里依赖只有一层，简单排序即可）；
2. 通过 deps 参数把已算出的位置传下去。
"""
import ast
import io

P = "scope/studio_core.py"
s = io.open(P, encoding="utf-8").read()

OLD = """        for tid, tp in self.targets.items():
            if hasattr(tp, "set_work_area"):
                tp.set_work_area(self._work_area_in_ref())
            pts = tp.update(ref, ref_hsv, ref_gray, t)"""

NEW = """        # 按依赖顺序执行（如 rod_tool 依赖 hand 的位置）
        order = list(self.targets.keys())
        order.sort(key=lambda k: 1 if getattr(self.targets[k], "depends", None) else 0)
        for tid in order:
            tp = self.targets[tid]
            if hasattr(tp, "set_work_area"):
                tp.set_work_area(self._work_area_in_ref())
            deps = {}
            dep = getattr(tp, "depends", None)
            if dep:
                deps[dep] = list(self.target_positions_ref.get(dep, []))
            pts = tp.update(ref, ref_hsv, ref_gray, t, deps=deps)"""

if OLD in s:
    s = s.replace(OLD, NEW, 1)
    print("已改为按依赖顺序执行目标定位")
else:
    print("未找到目标片段")

io.open(P, "w", encoding="utf-8").write(s)
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")

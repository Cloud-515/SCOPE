"""把涂抹器来源 auto 显式写入默认配置（自文档化），并重建配置。"""
import ast
import io
import os
import sys

P = "scope/studio_core.py"
s = io.open(P, encoding="utf-8").read()
OLD = '        g_dust.params = {"radius_px": 90, "on": 0.6, "heat_min": 1}'
NEW = '        g_dust.params = {"source": "auto", "radius_px": 90, "on": 0.6, "heat_min": 1}'
if OLD in s:
    io.open(P, "w", encoding="utf-8").write(s.replace(OLD, NEW, 1))
    print("已把 source=auto 写入默认参数")
else:
    print("未找到目标片段（可能已改）")
ast.parse(io.open(P, encoding="utf-8").read())

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.studio_core import StudioConfig  # noqa: E402

if os.path.exists("config/studio.json"):
    os.remove("config/studio.json")
c = StudioConfig.from_roi_json("config/roi.json")
c.save("config/studio.json")
g = [x for x in c.groups.values() if x.name == "吸尘区"][0]
print("已重建 config/studio.json")
print("  吸尘区:", g.block, g.params)
print("  目标定位:", {k: ("启用" if v["enabled"] else "停用") for k, v in c.targets.items()})
print("  校验:", c.validate() or "通过")

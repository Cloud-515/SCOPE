"""把 rod_tool 加入默认配置（from_roi_json），并重建 config/studio.json。"""
import ast
import io
import os
import sys

P = "scope/studio_core.py"
s = io.open(P, encoding="utf-8").read()
OLD = """        c.targets = {
            "hand": {"enabled": True, "params": {}},
            "applicator": {"enabled": True, "params": {}},
        }"""
NEW = """        c.targets = {
            "hand": {"enabled": True, "params": {}},
            "rod_tool": {"enabled": True, "params": {}},   # 手持棒状工具（吸尘器杆）
            "applicator": {"enabled": False, "params": {}},  # 旧方案：默认关（效果较差）
        }"""
if OLD in s:
    io.open(P, "w", encoding="utf-8").write(s.replace(OLD, NEW, 1))
    print("已把 rod_tool 加入默认目标定位")
else:
    print("未找到目标片段")

try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.studio_core import StudioConfig  # noqa: E402

if os.path.exists("config/studio.json"):
    os.remove("config/studio.json")
c = StudioConfig.from_roi_json("config/roi.json")
c.save("config/studio.json")
print("已重建 config/studio.json")
print("  目标定位:", {k: ("启用" if v["enabled"] else "停用") for k, v in c.targets.items()})
print("  校验:", c.validate() or "通过")

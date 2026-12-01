"""最终验证：配置状态 + 配置台冒烟 + 吸尘区来源设置。"""
import io
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.studio_core import StudioConfig  # noqa: E402


def main() -> None:
    if os.path.exists("config/studio.json"):
        c = StudioConfig.load("config/studio.json")
    else:
        c = StudioConfig.from_roi_json("config/roi.json")
        c.save("config/studio.json")
    g = [x for x in c.groups.values() if x.name == "吸尘区"][0]
    print("吸尘区积木:", g.block, "| 涂抹器来源:", g.params.get("source"))
    print("目标定位:", {k: ("启用" if v["enabled"] else "停用") for k, v in c.targets.items()})
    print("严格门控:", c.vision.strict_eval)
    print("校验:", c.validate() or "通过")

    print("\n配置台冒烟测试：")
    r = subprocess.run([sys.executable, "tools/smoketest_studio.py"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (r.stdout or "").strip().splitlines()[-3:]
    print("  " + "\n  ".join(tail))
    if r.returncode != 0:
        print("  失败:", (r.stderr or "")[-300:])


if __name__ == "__main__":
    main()

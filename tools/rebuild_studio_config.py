"""重建 config/studio.json 并做完整性检查。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.detector_blocks import block_choices  # noqa: E402
from scope.studio_core import StudioConfig  # noqa: E402
from scope.targets import target_choices  # noqa: E402


def main() -> None:
    if os.path.exists("config/studio.json"):
        os.remove("config/studio.json")
    c = StudioConfig.from_roi_json("config/roi.json")
    c.save("config/studio.json")
    print("已重建 config/studio.json")
    print("  区域组", len(c.groups), "区域", len(c.regions), "工步", len(c.steps))
    print("  目标定位:", {k: ("启用" if v.get("enabled") else "停用") for k, v in c.targets.items()})
    print("  校验:", c.validate() or "通过")

    back = StudioConfig.load("config/studio.json")
    print("  回读校验:", len(back.groups), len(back.regions), len(back.steps),
          "目标定位", list(back.targets))

    print("\n可选检测积木（配置台下拉框）:", [b[0] for b in block_choices()])
    print("可选目标定位（配置台下拉框）:", [t[0] for t in target_choices()])


if __name__ == "__main__":
    main()

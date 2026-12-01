"""最终自检：配置有效性 + 各组工具可用性 + 输出交付清单。"""
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.detector_blocks import block_choices  # noqa: E402
from scope.studio_core import StudioConfig  # noqa: E402


def main() -> None:
    print("=== 1. 配置有效性 ===")
    for path in ("config/studio.json", "config/roi.json"):
        if os.path.exists(path):
            c = StudioConfig.load(path) if "studio" in path else StudioConfig.from_roi_json(path)
            print(f"  {path}: {len(c.groups)} 组 / {len(c.regions)} 区域 / {len(c.steps)} 工步")
    c = StudioConfig.load("config/studio.json")
    problems = c.validate()
    print("  校验:", "通过" if not problems else problems)

    print("\n=== 2. 检测积木（下拉可选）===")
    for bid, name in block_choices():
        print(f"  {bid:<14} {name}")

    print("\n=== 3. 新增模块自检 ===")
    for mod in ("scope.detector_blocks", "scope.studio_core"):
        try:
            __import__(mod)
            print(f"  [OK] {mod}")
        except Exception as exc:      # noqa: BLE001
            print(f"  [失败] {mod}: {exc}")

    print("\n=== 4. 交付清单 ===")
    items = [
        ("配置台（图形界面）", "tools/config_studio.py"),
        ("检测积木注册表", "scope/detector_blocks.py"),
        ("配置模型与运行时", "scope/studio_core.py"),
        ("配置预览（无界面）", "tools/studio_preview.py"),
        ("按配置跑视频", "tools/run_config.py"),
        ("配置台使用说明", "docs/配置台使用说明.md"),
        ("优化方案文档", "docs/优化方案_物体动作层级.md"),
        ("配置文件", "config/studio.json"),
        ("原 ROI 配置", "config/roi.json"),
        ("原有流水线入口", "main.py"),
        ("项目说明", "README.md"),
    ]
    for label, path in items:
        ok = "OK  " if os.path.exists(path) else "缺失"
        size = f"{os.path.getsize(path) / 1024:.0f} KB" if os.path.exists(path) else "-"
        print(f"  [{ok}] {label:<18} {path:<38} {size}")


if __name__ == "__main__":
    main()

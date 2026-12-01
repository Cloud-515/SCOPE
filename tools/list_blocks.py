"""列出所有积木及其参数说明（验证 P1 新增积木已注册）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.detector_blocks import block_choices, describe_all  # noqa: E402


def main() -> None:
    print(f"积木总数 {len(block_choices())}")
    for bid, name in block_choices():
        print(f"  {bid:<16} {name}")
    d = describe_all()
    for tag in ("[checkpoint]", "[applicator_heat]", "[screw_state]"):
        i = d.find(tag)
        print(f"\n{'=' * 60}\n{d[i:i + 620] if i >= 0 else tag + ' 未找到'}")


if __name__ == "__main__":
    main()

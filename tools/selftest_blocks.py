"""自测：积木注册表、参数 schema、各积木在合成数据上的基本行为。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.detector_blocks import BLOCKS, DetectContext, block_choices, describe_all, make_block  # noqa: E402


class R:
    def __init__(self, rid, group="g"):
        self.id = rid
        self.group = group
        self.points = [[0, 0], [40, 0], [40, 40], [0, 40]]


def make_ctx(bgr, rects):
    return DetectContext(
        bgr=bgr,
        hsv=cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV),
        gray=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
        t=0.0, rects=rects,
    )


def main() -> None:
    print("=== 1. 积木清单 ===")
    for bid, name in block_choices():
        print(f"  {bid:<14} {name}")

    print("\n=== 2. 参数 schema 是否完整（供配置台自动生成表单）===")
    for bid, cls in BLOCKS.items():
        s = cls.schema()
        bad = [p for p in s["params"] if not p.get("label")]
        print(f"  {bid:<14} 参数 {len(s['params'])} 个"
              f"{'  [缺中文标签]' if bad else ''}")

    print("\n=== 3. 行为自测（合成图：区域A有黑线，区域B无）===")
    regions = [R("A"), R("B")]
    rects = {"A": (10, 10, 40, 40), "B": (60, 10, 40, 40)}
    bgr = np.full((60, 120, 3), 200, np.uint8)
    cv2.line(bgr, (28, 12), (30, 48), (30, 30, 30), 3)      # A 区画一条黑线

    blk = make_block("black_line", regions, {"confirm": 2, "min_history": 3})
    for i in range(24):
        ctx = make_ctx(bgr, rects)
        blk.update(ctx)
    print(f"  black_line : A 值={blk.value('A'):.3f} 达成={blk.reached('A')} | "
          f"B 值={blk.value('B'):.3f} 达成={blk.reached('B')}")
    print(f"              说明：A={blk.describe('A')} | B={blk.describe('B')}")

    bright = make_block("bright_block", regions)
    ctx = make_ctx(bgr, rects)
    bright.update(ctx)
    print(f"  bright_block: A={bright.value('A'):.2f} B={bright.value('B'):.2f} "
          f"(A 有黑线所以略低)")

    color = make_block("color", regions, {"h_lo": 0, "h_hi": 20, "s_min": 60, "v_min": 60})
    bgr2 = np.full((60, 120, 3), 200, np.uint8)
    bgr2[10:50, 60:100] = (60, 140, 230)          # B 区涂蓝
    color.update(make_ctx(bgr2, rects))
    print(f"  color      : A={color.value('A'):.3f} B={color.value('B'):.3f}")

    print("\n=== 4. 说明文本（会显示在配置台里）===")
    print(describe_all()[:600])


if __name__ == "__main__":
    main()

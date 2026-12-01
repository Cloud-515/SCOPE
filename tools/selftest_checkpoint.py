"""自测：注册表完整性 + 关卡积木的几何与判定行为（合成数据）。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.detector_blocks import (BLOCKS, DetectContext, block_choices,  # noqa: E402
                                   make_block)


class R:
    def __init__(self, rid, pts, group="g"):
        self.id = rid
        self.group = group
        self.points = pts

    def bbox(self):
        p = np.array(self.points, dtype=np.float32)
        x0, y0 = p.min(axis=0)
        x1, y1 = p.max(axis=0)
        return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


def ctx(img, rects, targets=None):
    return DetectContext(bgr=img, hsv=cv2.cvtColor(img, cv2.COLOR_BGR2HSV),
                         gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), t=0.0,
                         rects=rects, targets=targets or {})


def main() -> None:
    print("=== 1. 注册表 ===")
    for bid, name in block_choices():
        print(f"  {bid:<14} {name}")

    # 关卡积木：区域 0~400 宽，8 关 → 每关 50px。模拟手依次通过 1..5 关，然后乱跳
    print("\n=== 2. 关卡积木行为（目标依次通过 vs 乱跳）===")
    reg = R("A", [[0, 0], [400, 0], [400, 60], [0, 60]])
    rects = {"A": (0, 0, 400, 60)}
    img = np.full((80, 420, 3), 180, np.uint8)

    blk = make_block("checkpoint", [reg], {"gates": 8, "source": "hand",
                                           "require_order": 1, "confirm": 1,
                                           "band": 0.5, "needs": 0})
    # 依次通过第 1~8 关（每次喂入不同位置的手部点）
    order_ok = []
    for k in range(8):
        px = 25 + k * 50
        for _ in range(2):
            blk.update(ctx(img, rects, {"hand": [(px, 30)]}))
        order_ok.append(blk.describe("A"))
    print("  顺序通过：", order_ok[0], "->", order_ok[-1], "达成:", blk.reached("A"))
    boxes = blk.gate_boxes(reg)
    print("  关卡矩形（应为 8 个 50x60）：", [(round(b[0]), round(b[2])) for b in boxes[:8]])

    blk2 = make_block("checkpoint", [reg], {"gates": 8, "source": "hand",
                                            "require_order": 1, "confirm": 1, "needs": 0})
    for k in [0, 4, 1, 6]:
        for _ in range(2):
            blk2.update(ctx(img, rects, {"hand": [(25 + k * 50, 30)]}))
    print("  乱跳通过：", blk2.describe("A"), "达成:", blk2.reached("A"),
          "（顺序约束应判不通过）")

    blk3 = make_block("checkpoint", [reg], {"gates": 8, "source": "hand",
                                            "require_order": 0, "confirm": 1, "needs": 0})
    for k in [0, 4, 1, 6]:
        for _ in range(2):
            blk3.update(ctx(img, rects, {"hand": [(25 + k * 50, 30)]}))
    print("  乱跳+不要求顺序：", blk3.describe("A"), "达成:", blk3.reached("A"),
          "（4/8 应不达成）")

    print("\n=== 3. 运动源（无需目标定位）===")
    blk4 = make_block("checkpoint", [reg], {"gates": 4, "source": "motion",
                                            "confirm": 3, "motion_hot": 0.15})
    for f in range(12):
        img2 = np.full((80, 420, 3), 180, np.uint8)
        x = 10 + f * 34
        img2[10:50, x:x + 30] = 20          # 一块"运动"扫过
        blk4.update(ctx(img2, rects))
    print("  运动扫过：", blk4.describe("A"), "达成:", blk4.reached("A"))


if __name__ == "__main__":
    main()

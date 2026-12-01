"""打印锚点匹配的中间结果：模板位置 / 期望位置 / 实际匹配位置。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.anchor import CornerAnchor  # noqa: E402


def main() -> None:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from test_anchor_unit import make_scene  # noqa: E402

    scene = make_scene()
    quad = [[320, 220], [1280, 240], [1240, 700], [280, 700]]

    for s, tx, ty in ((0.90, 60, 30), (1.12, -70, -25)):
        fwd = np.array([[s, 0, tx], [0, s, ty]], np.float64)
        cur = cv2.warpAffine(scene, cv2.invertAffineTransform(fwd),
                             (scene.shape[1], scene.shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(180, 180, 180))
        anchor = CornerAnchor(quad, scale=1.0,
                              params={"interval": 1, "min_score": 0.3,
                                      "template_scales": "0.80,0.85,0.90,0.95,1.00,1.06,1.12,1.18,1.25",
                                      "max_residual": 20.0, "patch_px": 120})
        anchor.set_reference(scene)
        print(f"\n=== 真值 缩放{s} 平移({tx},{ty}) ===")
        for i in range(4):
            pt, score = anchor._match_one(cur, i)
            exp = (quad[i][0] * s + tx, quad[i][1] * s + ty)
            err = 0.0 if pt is None else float(np.hypot(pt[0] - exp[0], pt[1] - exp[1]))
            print(f"  角{i}: 模板 {quad[i]}  期望 ({exp[0]:7.1f},{exp[1]:7.1f})  "
                  f"匹配 {('—' if pt is None else f'({pt[0]:7.1f},{pt[1]:7.1f})')}  "
                  f"得分 {score:.3f}  偏差 {err:7.1f}px")
        res = anchor.update(cur, force=True)
        print(f"  -> 命中 {res.found}/4，估计缩放 {res.scale:.3f}，逐角得分 "
              f"{np.round(res.scores, 2).tolist()}")


if __name__ == "__main__":
    main()

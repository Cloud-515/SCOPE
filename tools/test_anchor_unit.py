"""CornerAnchor 的受控单元测试。

自己渲染一张带独特纹理与角标记的画面（大画布，变换后内容不出界），
施加已知相似变换，检验 Anchor 能否把变换精确估回、并把模板点位正确映射。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.anchor import CornerAnchor  # noqa: E402


def make_scene(w: int = 1600, h: int = 900, seed: int = 7) -> np.ndarray:
    """造一张有丰富纹理的"工件"图：随机方块噪声 + 四角独特标记。"""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 180, np.uint8)
    # 确定性纹理（小方块网格，带随机亮度）
    for y in range(100, h - 100, 40):
        for x in range(120, w - 120, 40):
            v = int(rng.integers(60, 230))
            cv2.rectangle(img, (x, y), (x + 26, y + 26), (v, v, min(255, v + 20)), -1)
    # 四个角放独特标记（圆+十字），保证模板可辨识
    for i, (cx, cy) in enumerate([(320, 220), (1280, 240), (1240, 700), (280, 700)]):
        cv2.circle(img, (cx, cy), 26, (20, 20, 200 - i * 40), -1)
        cv2.line(img, (cx - 34, cy), (cx + 34, cy), (0, 255, 255), 3)
        cv2.line(img, (cx, cy - 34), (cx, cy + 34), (0, 255, 255), 3)
    return img


def main() -> None:
    scene = make_scene()
    quad = [[320, 220], [1280, 240], [1240, 700], [280, 700]]
    probe = [[430, 300], [1100, 330], [1000, 620], [380, 640]]

    print("=== 受控测试：大画布、变换后内容不出界 ===")
    print(f"{'变换':<26}{'命中':>5}{'估计缩放':>10}{'角点误差px':>12}{'模板点位误差px':>15}")
    for name, s, tx, ty in [
        ("恒等", 1.00, 0, 0),
        ("缩小 0.90 + 平移", 0.90, 60, 30),
        ("放大 1.12 + 平移", 1.12, -70, -25),
        ("放大 1.25 + 平移", 1.25, -120, -40),
    ]:
        fwd = np.array([[s, 0, tx], [0, s, ty]], np.float64)
        # cv2.warpAffine 未设 WARP_INVERSE_MAP 时，传入矩阵是『源->目标』正向变换
        # （内部自行求逆）。实测：M=[[2,0,0],[0,2,0]] 把内容放大 2 倍。
        cur = cv2.warpAffine(scene, fwd, (scene.shape[1], scene.shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(180, 180, 180))
        anchor = CornerAnchor(quad, scale=1.0,
                              params={"interval": 1, "min_score": 0.3,
                                      "template_scales": "0.80,0.85,0.90,0.95,1.00,1.06,1.12,1.18,1.25",
                                      "max_residual": 20.0, "patch_px": 120})
        anchor.set_reference(scene)
        res = anchor.update(cur, force=True)
        exp = np.array(quad, np.float32) * s + np.array([tx, ty], np.float32)
        got = anchor.transform_points(quad)
        err = float(np.mean(np.linalg.norm(got - exp, axis=1)))
        exp_p = np.array(probe, np.float32) * s + np.array([tx, ty], np.float32)
        got_p = anchor.transform_points(probe)
        errp = float(np.mean(np.linalg.norm(got_p - exp_p, axis=1)))
        print(f"{name:<26}{res.found:>5}{res.scale:>10.3f}{err:>12.2f}{errp:>15.2f}")

    print("\n说明：误差 < 3px 表示模板点位可精确套入缩放后的工件；")
    print("      真值缩放 1.12 / 1.25 时若误差变大，说明模板缩放档位不够密。")


if __name__ == "__main__":
    main()

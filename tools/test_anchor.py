"""验证 CornerAnchor：合成变换测试（证明数学正确）+ 真实视频稳定性测试。

合成测试：把参考帧人为缩放/平移后，看 Anchor 是否能估回该变换，
并把模板点位正确映射到新位置上（这是"换型号/换摆位等比缩放套入"的核心能力）。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.anchor import CornerAnchor  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"


def corner_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(np.asarray(a, np.float32) - np.asarray(b, np.float32),
                                        axis=1)))


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    cap.release()
    scale = 0.5
    tracker = SceneTracker(ref, scale=scale)
    ref_view = tracker.warp_to_reference(ref)
    quad = list(map(list, roi.board_quad))

    print("=== 1. 合成变换测试（人为缩放/平移，看能否估回并正确缩放模板）===")
    print(f"{'变换':<28}{'命中':>5}{'估计缩放':>10}{'角点误差px':>12}{'模板点误差px':>14}")
    # 选几个代表性的模板点（焊环行列角点）做验证
    probe = [roi.rings[0].quad[0], roi.rings[6].quad[2], roi.rings[-1].quad[2],
             roi.rings[5].quad[1]]

    cases = [
        ("原样（应 ≈ 1.000）", 1.00, 0, 0),
        ("缩小 0.90 并右移", 0.90, 60, 20),
        ("放大 1.12 并左移", 1.12, -50, -10),
    ]
    for name, s, tx, ty in cases:
        # 注意：cv2.warpAffine 接受的是「目标坐标 -> 源坐标」的映射，
        # 而我们希望内容按 fwd（源 -> 目标）变化，所以要传入它的逆。
        fwd = np.array([[s, 0, tx], [0, s, ty]], dtype=np.float64)
        M_inv = cv2.invertAffineTransform(fwd)
        cur = cv2.warpAffine(ref_view, M_inv, (ref_view.shape[1], ref_view.shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        anchor = CornerAnchor(quad, scale=scale, params={"interval": 1, "min_score": 0.4})
        anchor.set_reference(ref_view)
        res = anchor.update(cur, force=True)
        # 期望：模板四角映射到 fwd·quad（全分辨率坐标下平移要除以 scale）
        expect_quad = np.array(quad, np.float32) * s + np.array([tx / scale, ty / scale], np.float32)
        got_quad = anchor.transform_points(quad)
        expect_probe = np.array(probe, np.float32) * s + \
            np.array([tx / scale, ty / scale], np.float32)
        got_probe = anchor.transform_points(probe)
        print(f"{name:<28}{res.found:>5}{res.scale:>10.3f}"
              f"{corner_err(got_quad, expect_quad):>12.1f}{corner_err(got_probe, expect_probe):>14.1f}")

    print("\n=== 2. 真实视频稳定性（工件未变，应≈不动）===")
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ref2 = cap.read()[1]
    tracker = SceneTracker(ref2, scale=scale)
    anchor = CornerAnchor(quad, scale=scale, params={"interval": 1, "min_score": 0.5})
    anchor.set_reference(tracker.warp_to_reference(ref2))
    print(f"{'时刻':>7}{'命中':>5}{'缩放':>8}{'平移(dx,dy)':>16}{'最低分':>8}{'角点偏移px':>12}")
    idx = ref_f
    for _ in range(400):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        idx += 1
        if (idx - ref_f) % 100:
            continue
        view = tracker.warp_to_reference(frame)
        res = anchor.update(view, force=True)
        M = anchor.to_view()
        moved = corner_err(anchor.transform_points(quad), quad)
        print(f"{idx / fps:7.1f}{res.found:>5}{res.scale:>8.3f}"
              f"({M[0, 2]:+7.1f},{M[1, 2]:+6.1f}){min(res.scores):>8.2f}{moved:>12.1f}")
    cap.release()


if __name__ == "__main__":
    main()

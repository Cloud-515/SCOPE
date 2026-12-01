"""对比不同「锚点四角」的定位质量：外接框四角 vs 焊盘阵列四角。

结论用于确定默认锚点该怎么取（模板必须有独特纹理）。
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


def quad_from_rings(roi) -> list:
    """用最外圈焊环的外角拼一个更"有纹理"的锚点四边形。"""
    rings = roi.rings
    rows = {}
    for r in rings:
        rows.setdefault(r.extra.get("row", 0), []).append(r)
    r0 = sorted(rows[min(rows)], key=lambda x: x.extra["col"])
    rl = sorted(rows[max(rows)], key=lambda x: x.extra["col"])
    tl = r0[0].quad[np.argmin(np.array(r0[0].quad).sum(axis=1))]
    tr = r0[-1].quad[np.argmin(np.array(r0[-1].quad)[:, 1] - np.array(r0[-1].quad)[:, 0])]
    br = rl[-1].quad[np.argmax(np.array(rl[-1].quad).sum(axis=1))]
    bl = rl[0].quad[np.argmax(np.array(rl[0].quad)[:, 1] - np.array(rl[0].quad)[:, 0])]
    return [list(map(float, p)) for p in (tl, tr, br, bl)]


def probe_pts(roi) -> list:
    return [roi.rings[0].quad[0], roi.rings[6].quad[2], roi.rings[-1].quad[2],
            roi.rings[5].quad[1]]


def run_case(name: str, quad: list, roi, ref_view, scale: float, s: float, tx: float, ty: float):
    fwd = np.array([[s, 0, tx], [0, s, ty]], dtype=np.float64)
    cur = cv2.warpAffine(ref_view, cv2.invertAffineTransform(fwd),
                         (ref_view.shape[1], ref_view.shape[0]),
                         flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    anchor = CornerAnchor(quad, scale=scale, params={"interval": 1, "min_score": 0.35, "template_scales": "0.80,0.85,0.90,0.95,1.00,1.06,1.12,1.18,1.25", "max_residual": 20.0})
    anchor.set_reference(ref_view)
    res = anchor.update(cur, force=True)
    expect = np.array(quad, np.float32) * s + np.array([tx / scale, ty / scale], np.float32)
    got = anchor.transform_points(quad)
    err = float(np.mean(np.linalg.norm(got - expect, axis=1)))
    # 逐角偏差（诊断哪个角匹错了）
    per = np.linalg.norm(got - expect, axis=1)
    print(f"  {name:<26} 命中{res.found}/4 估计缩放 {res.scale:.3f} (真值 {s:.2f})  "
          f"角点误差 {err:6.1f}px  逐角 {np.round(per, 1).tolist()}  得分 "
          f"{np.round(res.scores, 2).tolist()}")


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

    board = [list(map(float, p)) for p in roi.board_quad]
    rings = quad_from_rings(roi)
    print("外接框四角:", [[round(v) for v in p] for p in board])
    print("焊盘阵列四角:", [[round(v) for v in p] for p in rings])

    for qname, quad in (("外接框四角", board), ("焊盘阵列四角", rings)):
        print(f"\n[{qname}]")
        run_case("原样", quad, roi, ref_view, scale, 1.0, 0, 0)
        run_case("缩小 0.90 + 右移", quad, roi, ref_view, scale, 0.90, 60, 20)
        run_case("放大 1.12 + 左移", quad, roi, ref_view, scale, 1.12, -50, -10)


if __name__ == "__main__":
    main()

"""逐部件耗时剖析：定位流水线瓶颈。"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig  # noqa: E402
from scope.detectors import (CornerShimDetector, EdgeSweepDetector, WeldMarkDetector,
                             DustCoverageDetector)  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402
from scope.hud import Hud  # noqa: E402

VIDEO = "参考视频.mp4"
REF_T = 26.4
N = 30


def bench(label, fn, n=N):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    dt = (time.perf_counter() - t0) / n * 1000
    print(f"  {label:38s} {dt:8.2f} ms")


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(REF_T * fps))
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)
    frames = []
    for _ in range(N + 2):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()

    for f in frames:
        tracker.update(f)

    print("== 单部件耗时 ==")
    bench("tracker.update(1080p)", lambda: tracker.update(frames[0]))
    f2ref = tracker.frame_to_ref_matrix()
    bench("to_rectified(1080p->1300x430)",
          lambda: roi.to_rectified(frames[0], f2ref))
    rect = roi.to_rectified(frames[0], f2ref)

    corner = CornerShimDetector(roi)
    edge = EdgeSweepDetector(roi)
    weld = WeldMarkDetector(roi)
    vac = DustCoverageDetector(roi)
    bench("corner.update", lambda: corner.update(rect))
    bench("edge.update", lambda: edge.update(rect))
    bench("weld.update（黑帽）", lambda: weld.update(rect, 1.0))
    bench("vacuum.update（MOG2）", lambda: vac.update(rect, active=True))
    bench("cvtColor(1300x430)", lambda: cv2.cvtColor(rect, cv2.COLOR_BGR2HSV))
    bench("MOG2.apply", lambda: vac.bg.apply(rect, learningRate=0.0025))
    bench("blackhat 13x13", lambda: cv2.morphologyEx(
        cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY), cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))))

    hud = Hud(roi)
    heat = vac.heat_overlay(roi.rect_size)
    fsm = __import__("scope.fsm", fromlist=["ProcessFsm"]).ProcessFsm()
    st = fsm.update(0, corners=corner.states, edges=edge.states, weld=weld, vacuum=vac)
    print("== 渲染 ==")
    bench("heat_overlay 生成", lambda: vac.heat_overlay(roi.rect_size))
    bench("ref_to_frame_matrix", lambda: tracker.ref_to_frame_matrix())
    bench("quad_to_frame x1", lambda: roi.quad_to_frame(roi.board_quad, tracker.ref_to_frame_matrix()))
    r2f = tracker.ref_to_frame_matrix()
    hr = roif_h = roi.H_board_inv
    bench("warpPerspective 热力图->原帧", lambda: cv2.warpPerspective(
        heat, r2f @ roif_h, (1920, 1080), flags=cv2.INTER_LINEAR))
    bench("frame.copy", lambda: frames[0].copy())
    bench("fillPoly 58x", lambda: [cv2.fillPoly(frames[0], [np.int32(np.round(
        roi.quad_to_frame(r.quad, r2f)))], (0, 255, 0)) for r in roi.rings])
    bench("draw_overlay 全量", lambda: hud.draw_overlay(
        frames[0].copy(), tracker, weld.states, edge.states, corner.states, st,
        heat_rgba=heat, rect_bgr=rect))
    hud.show_rings = False
    bench("draw_overlay 不含焊环", lambda: hud.draw_overlay(
        frames[0].copy(), tracker, weld.states, edge.states, corner.states, st,
        heat_rgba=heat, rect_bgr=rect))
    hud.show_rings = True
    bench("draw_overlay 无热力图", lambda: hud.draw_overlay(
        frames[0].copy(), tracker, weld.states, edge.states, corner.states, st,
        heat_rgba=None, rect_bgr=rect))
    bench("draw_panel", lambda: hud.draw_panel(frames[0].copy(), st, tracker, weld.states, 30.0))

    print("== 组合 ==")
    def full(t=1.0):
        f2r = tracker.frame_to_ref_matrix()
        r = roi.to_rectified(frames[0], f2r)
        c = corner.update(r)
        e = edge.update(r)
        w = weld.update(r, t)
        v = vac.update(r, active=True)
        return c, e, w, v
    bench("检测四项合计", full)


if __name__ == "__main__":
    main()

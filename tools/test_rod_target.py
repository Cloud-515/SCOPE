"""验证 RodToolTarget：吸尘阶段成功率、工作端位置、与手部定位的配合、耗时。

同时检查 4 条工程建议是否生效：
1. 闭运算核自适应（打印实际核尺寸）；
2. 长度外推兜底（统计触发次数）；
3. EMA 冷启动 α=1（打印 α 与原因）；
4. 边界安全（构造手在画面边缘的场景，确认不崩）。
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig  # noqa: E402
from scope.targets import make_target, target_choices  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
OUT = "frames/rod"
T_VAC = (60.0, 88.0)      # 吸尘阶段
T_OTHER = (30.0, 58.0)    # 非吸尘阶段（应几乎不定位）


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    print("目标定位器:", [t[0] for t in target_choices()])
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    hand = make_target("hand")
    rod = make_target("rod_tool")
    # 与运行时一致：注入作业区（参考视图坐标），供"排除工件平面内像素"使用
    board_view = [[float(x) * 0.5, float(y) * 0.5] for x, y in roi.board_quad]
    rod.set_work_area(board_view)

    def run(t0: float, t1: float, tag: str, save: bool = False):
        f0 = int(t0 * fps)
        f1 = int(t1 * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        idx = f0
        n_hit = n_tot = 0
        dts = []
        samples = []
        while idx < f1:
            ok, frame = cap.read()
            if not ok:
                break
            tracker.update(frame)
            view = tracker.warp_to_reference(frame)
            hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
            t = idx / fps
            t0s = time.perf_counter()
            hands = hand.update(view, hsv, gray, t)
            pts = rod.update(view, hsv, gray, t, deps={"hand": hands})
            dts.append((time.perf_counter() - t0s) * 1000)
            n_tot += 1
            if pts:
                n_hit += 1
                if save and n_hit % 40 == 0:
                    vis = view.copy()
                    for hp in hands:
                        cv2.circle(vis, (int(hp[0]), int(hp[1])), 14, (60, 200, 255), 2)
                    cv2.circle(vis, (int(pts[0][0]), int(pts[0][1])), 12, (0, 255, 0), 3)
                    cv2.putText(vis, f"tip t={t:.0f}s", (int(pts[0][0]) + 14,
                                                          int(pts[0][1])),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                    cv2.imwrite(f"{OUT}/{tag}_{int(t):03d}s.jpg", vis,
                                [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                samples.append(rod.last_info)
            idx += 1
        rate = n_hit / max(1, n_tot)
        print(f"\n[{tag}] {t0:.0f}~{t1:.0f}s：定位成功 {n_hit}/{n_tot} = {rate * 100:.0f}%  "
              f"平均耗时 {np.mean(dts):.2f} ms/帧（含手部定位）")
        if samples:
            print("   样本:", samples[len(samples) // 2])
        return rate

    rate_vac = run(*T_VAC, "vac", save=True)
    rate_other = run(*T_OTHER, "other")
    print(f"\n外推兜底触发次数: {rod.extrapolated}")

    # 边界安全测试：手位置强行放到画面四角
    print("\n[边界安全] 把手位置放到参考视图四角，确认不越界崩溃：")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(70 * fps))
    ok, frame = cap.read()
    tracker.update(frame)
    view = tracker.warp_to_reference(frame)
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    for corner in [(5, 5), (w - 5, 5), (5, h - 5), (w - 5, h - 5), (0, 0), (w, h)]:
        try:
            rod.reset()
            out = rod.update(view, hsv, gray, 70.0, deps={"hand": [corner]})
            print(f"   手位置 {corner} → {'定位到 ' + str((round(out[0][0]), round(out[0][1]))) if out else '未定位'}  "
                  f"（无异常）")
        except Exception as exc:      # noqa: BLE001
            print(f"   手位置 {corner} → 崩溃: {type(exc).__name__}: {exc}")
    cap.release()
    print(f"\n可视化已写入 {OUT}/")


if __name__ == "__main__":
    main()

"""验证「模型积木（ONNX/YOLO）」：用真实 yolov8n.onnx 推理，并测量耗时。

测试方式：以一个覆盖"人手常出现的区域"的检测框，目标类别设为 person，
看能否在工人手臂所在区域稳定检出、以及推理耗时。
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.detector_blocks import DetectContext, block_choices, make_block  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
MODEL = "yolov8n.onnx"
TIMES = [10.0, 30.0, 50.0, 75.0]


class R:
    def __init__(self, rid, pts):
        self.id = rid
        self.group = "g"
        self.points = pts


def main() -> None:
    print("积木清单:", [b[0] for b in block_choices()])
    if not os.path.exists(MODEL):
        print(f"缺少 {MODEL}，先运行 tools/export_onnx.py")
        return

    roi = RoiConfig.load("config/roi.json")
    # 用整幅工件区 + 上方人手活动区作为检测区域
    board = [[float(x), float(y)] for x, y in roi.board_quad]
    xs = [p[0] for p in board]
    ys = [p[1] for p in board]
    upper = [[min(xs), max(0, min(ys) - 260)], [max(xs), max(0, min(ys) - 260)],
             [max(xs), max(ys)], [min(xs), max(ys)]]
    region = R("R1", upper)

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    print(f"\n可用类别名（COCO 前 5）: 见 ultralytics；此处用 target_class=person 测试")
    print(f"{'时刻':>7}{'耗时ms':>10}{'检出数':>8}{'最好得分':>10}  说明")
    want = {int(t * fps): t for t in TIMES}
    idx = ref_f
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in want:
            rect_img = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            rect = roi.rect(region) if hasattr(roi, "rect") else None
            # 用 H_board 把区域点映射到矫正图取矩形
            pts = np.array(region.points, np.float32).reshape(-1, 1, 2)
            m = cv2.perspectiveTransform(pts, roi.H_board).reshape(-1, 2)
            x0, y0 = m.min(axis=0)
            x1, y1 = m.max(axis=0)
            box = (int(x0), int(y0), int(max(1, x1 - x0)), int(max(1, y1 - y0)))

            blk = make_block("model", [region], {
                "model_path": MODEL, "input_size": 416, "conf": 0.3,
                "target_class": "person", "scope": "region", "interval": 1, "on": 0.4,
            })
            hsv = cv2.cvtColor(rect_img, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(rect_img, cv2.COLOR_BGR2GRAY)
            ctx = DetectContext(bgr=rect_img, hsv=hsv, gray=gray, t=idx / fps,
                                rects={region.id: box})
            t0 = time.perf_counter()
            blk.update(ctx)
            dt = (time.perf_counter() - t0) * 1000
            print(f"{idx / fps:7.1f}{dt:10.1f}{blk._count[0]:8d}{blk.value(region.id):10.2f}  "
                  f"{blk.describe(region.id)}  达成={blk.reached(region.id)}")
            want.pop(idx)
        idx += 1
    cap.release()

    print("\n说明：person 类能否检出取决于画面里工人是否落在该区域内；")
    print("      本测试主要验证「加载模型 → 推理 → 按类别筛选 → 区域归属」链路可用。")


if __name__ == "__main__":
    main()

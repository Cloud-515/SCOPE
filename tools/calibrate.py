#!/usr/bin/env python
"""交互式 ROI 标定工具：在视频某帧上用鼠标拖拽框选 ROI，输出配置片段。

用法
----
python tools/calibrate.py --video 参考视频.mp4 --at 26.4 --type rings
python tools/calibrate.py --video 新工位.mp4 --at 3.0  --type zones

操作
----
- 鼠标左键拖拽：绘制一个 ROI 四边形（当前实现为矩形，可直接用于“正对镜头”的工位）
- U 键：撤销上一个
- S 键：保存到 --out 指定的 JSON
- Q / ESC：退出

说明：本项目推荐用“贴合实物平面的四边形”定义 ROI。若现场机位倾斜，建议：
1. 先在此工具里框出工件平面的四个角，作为 roi_main_board；
2. 用 tools/import_quads.py 把在标注图上画的框映射到参考帧（自动带透视）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Calibrator:
    def __init__(self, frame: np.ndarray, kind: str, out_path: str) -> None:
        self.frame = frame
        self.canvas = frame.copy()
        self.kind = kind
        self.out_path = out_path
        self.rects: list[list[int]] = []
        self.dragging = False
        self.p0 = (0, 0)
        self.p1 = (0, 0)

    def _redraw(self) -> None:
        img = self.frame.copy()
        for i, (x, y, w, h) in enumerate(self.rects):
            col = (0, 200, 255) if i + 1 != len(self.rects) else (0, 0, 255)
            cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
            cv2.putText(img, str(i + 1), (x + 4, y + 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
        if self.dragging:
            cv2.rectangle(img, self.p0, self.p1, (255, 0, 0), 1)
        cv2.putText(img, f"type={self.kind}  count={len(self.rects)}  "
                        f"[拖拽]框选 [U]撤销 [S]保存 [Q]退出",
                    (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        self.canvas = img

    def on_mouse(self, event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.p0 = (x, y)
            self.p1 = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.p1 = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.dragging = False
            x0, y0 = min(self.p0[0], self.p1[0]), min(self.p0[1], self.p1[1])
            w, h = abs(self.p1[0] - self.p0[0]), abs(self.p1[1] - self.p0[1])
            if w > 4 and h > 4:
                self.rects.append([x0, y0, w, h])
        self._redraw()

    def save(self) -> None:
        data = {"kind": self.kind, "rects": self.rects}
        os.makedirs(os.path.dirname(os.path.abspath(self.out_path)), exist_ok=True)
        with open(self.out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"已保存 {len(self.rects)} 个 ROI 到 {self.out_path}")

    def run(self) -> None:
        cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("calibrate", self.on_mouse)
        self._redraw()
        while True:
            cv2.imshow("calibrate", self.canvas)
            k = cv2.waitKey(30) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord("u") and self.rects:
                self.rects.pop()
                self._redraw()
            if k == ord("s"):
                self.save()
        cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description="ROI 交互标定")
    ap.add_argument("--video", required=True)
    ap.add_argument("--at", type=float, default=0.0, help="取帧时间（秒）")
    ap.add_argument("--type", default="rings", help="ROI 类型标记")
    ap.add_argument("--out", default="config/roi_calibrated.json")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, args.at * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("读取视频帧失败")
    print(f"帧尺寸 {frame.shape[1]}x{frame.shape[0]}")
    Calibrator(frame, args.type, args.out).run()


if __name__ == "__main__":
    main()

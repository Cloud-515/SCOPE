"""生成/迭代 ROI 配置（config/roi.json）并渲染校验图。

参数集中在本文件顶部，便于按校验图反调。
参考坐标系 = 参考帧（t=26.4s）的原始 1920x1080 像素。
"""
import json
import math
import os
import sys

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"
OUT_JSON = "config/roi.json"
OUT_VIS = "frames/stable/roi_check.jpg"

# ---------------------------------------------------------------- 可调参数
# 黄色 FPC 条上椭圆孔实测位置（焊接开口，也是列间距的基准，含透视收缩）
OVAL_X = [223, 357, 488, 619, 749, 874, 997, 1119, 1239, 1359, 1477, 1710]
OVAL_X.insert(11, 1593.5)          # 补一个漏检
SLOPE = 0.0                        # 行线斜率（实测焊盘行基本水平）

ROW_Y = [365, 470, 686]            # 三行焊盘中心 y（“亮且低饱和”掩膜实测）
ROW_H = [60, 58, 80]               # 三行焊盘高度（透视：近处行更高）
ROW_REF_X = 290

PAD_W = 104                        # 焊盘外框宽度（列间距约 125）

# 工件整体范围（主工作区 ROI）
BOARD = (185, 295, 1560, 495)      # x, y, w, h
# 四角（角件/垫块位置）
CORNERS = [
    (188, 296, 150, 130),          # 左上
    (1596, 296, 150, 130),         # 右上
    (188, 640, 150, 130),          # 左下
    (1596, 640, 150, 130),         # 右下
]
# 两条长边（远边 / 近边）
LONG_EDGES = [
    (185, 296, 1560, 58),          # 远长边（图上边，黑色盖板条）
    (185, 700, 1560, 100),         # 近长边（图下边，含绿色长条）
]
# ---------------------------------------------------------------- 生成


def main() -> None:
    cols = [(OVAL_X[i] + OVAL_X[i + 1]) / 2.0 for i in range(len(OVAL_X) - 1)]

    def row_y(row_idx: int, x: float) -> float:
        return ROW_Y[row_idx] + SLOPE * (x - ROW_REF_X)

    weld_rings = []
    for ri in range(len(ROW_Y)):
        for ci, cx in enumerate(cols):
            cy = row_y(ri, cx)
            x = cx - PAD_W / 2
            y = cy - ROW_H[ri] / 2
            weld_rings.append({
                "row": ri, "col": ci,
                "rect": [round(x, 1), round(y, 1), PAD_W, ROW_H[ri]],
            })

    roi = {
        "video": "参考视频.mp4",
        "reference_time": 26.4,
        "frame_size": [1920, 1080],
        "note": "坐标基于参考帧原始像素；焊盘位于相邻两个 FPC 椭圆孔中点，行列按实测透视布置",
        "params": {"slope": SLOPE, "row_y": ROW_Y, "row_h": ROW_H, "row_ref_x": ROW_REF_X,
                   "oval_x": OVAL_X, "pad_w": PAD_W},
        "roi_main_board": {"rect": list(BOARD)},
        "roi_corners": [{"rect": list(r), "name": n} for r, n in
                        zip(CORNERS, ["左上", "右上", "左下", "右下"])],
        "roi_long_edges": [{"rect": list(r), "name": n} for r, n in
                           zip(LONG_EDGES, ["远长边", "近长边"])],
        "roi_weld_rings": weld_rings,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(roi, f, ensure_ascii=False, indent=2)
    print(f"写入 {OUT_JSON}: 焊环 {len(weld_rings)} 个 "
          f"({len(ROW_Y)} 行 x {len(cols)} 列)")

    # 渲染校验图
    img = cv2.imread(PLATE)
    vis = img.copy()
    ov = vis.copy()
    x, y, w, h = BOARD
    cv2.rectangle(ov, (x, y), (x + w, y + h), (255, 128, 0), -1)
    for r, n in zip(LONG_EDGES, ["远长边", "近长边"]):
        x, y, w, h = r
        cv2.rectangle(ov, (x, y), (x + w, y + h), (0, 200, 255), -1)
    for r, n in zip(CORNERS, ["左上", "右上", "左下", "右下"]):
        x, y, w, h = r
        cv2.rectangle(ov, (x, y), (x + w, y + h), (255, 0, 255), -1)
    vis = cv2.addWeighted(ov, 0.25, vis, 0.75, 0)

    x, y, w, h = BOARD
    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 128, 0), 3)
    for r in LONG_EDGES:
        x, y, w, h = r
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 255), 3)
    for r in CORNERS:
        x, y, w, h = r
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 255), 3)
    for i, wr in enumerate(weld_rings):
        x, y, w, h = wr["rect"]
        cv2.rectangle(vis, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), 2)
    cv2.putText(vis, f"weld rings: {len(weld_rings)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(OUT_VIS, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    print(f"写入 {OUT_VIS}")

    # 同时输出左/右半区放大校验图
    for tag, (cx, cw) in {"L": (150, 900), "R": (900, 900)}.items():
        crop = vis[250:820, cx:cx + cw]
        cv2.imwrite(f"frames/stable/roi_check_{tag}.jpg", crop,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    print("写入 frames/stable/roi_check_L.jpg 与 roi_check_R.jpg")


if __name__ == "__main__":
    main()

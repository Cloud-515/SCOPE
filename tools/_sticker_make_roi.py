# -*- coding: utf-8 -*-
"""生成贴纸专用 ROI 组：复制现框 + 朝面板中心扩 25px。

写 CL01.json（groups 里加 long_sticker）与 roi.json（加 roi_long_sticker），
原 long_edges 一字不动；两个文件都先备份。
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys

import cv2
import numpy as np

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
from scope.roi import PlaneHomography  # noqa: E402

PAD_IN = 25.0


def expand_inboard(quads, board, rect_size):
    ph = PlaneHomography(board, rect_size)
    H = float(rect_size[1])
    out = []
    for item in quads:
        name = item.get("name", "长边")
        poly = cv2.perspectiveTransform(
            np.array(item["quad"], np.float32).reshape(-1, 1, 2), ph.H_board).reshape(-1, 2)
        p = poly.copy()
        inner_down = p[:, 1].mean() < H / 2.0        # 远长边在上方 -> 内侧朝下
        idx = np.argsort(p[:, 1])[-2:] if inner_down else np.argsort(p[:, 1])[:2]
        p[idx, 1] += PAD_IN if inner_down else -PAD_IN
        back = cv2.perspectiveTransform(p.reshape(-1, 1, 2), ph.H_board_inv).reshape(-1, 2)
        quad = [[round(float(x), 2), round(float(y), 2)] for x, y in back]
        out.append({"name": name, "quad": quad})
        print("  %s rect %s -> %s" % (
            name,
            [round(float(v), 1) for v in (poly[:, 0].min(), poly[:, 1].min(),
                                          poly[:, 0].max(), poly[:, 1].max())],
            [round(float(v), 1) for v in (p[:, 0].min(), p[:, 1].min(),
                                          p[:, 0].max(), p[:, 1].max())]))
    return out


# ---------------- CL01
cal_path = os.path.join(ROOT, "config", "calib", "CL01.json")
cal = json.load(io.open(cal_path, encoding="utf-8"))
groups = {g["name"]: g for g in cal["groups"]}
board = groups["main_board"]["rois"][0]["quad"]
print("CL01 长边:")
sticker = expand_inboard(groups["long_edges"]["rois"], board, cal["rectified_size"])
names = [g["name"] for g in cal["groups"]]
if "long_sticker" in names:
    cal["groups"][names.index("long_sticker")] = {
        "name": "long_sticker", "kind": "bands", "rois": sticker, "grid": {}}
else:
    at = names.index("long_edges") + 1
    cal["groups"].insert(at, {"name": "long_sticker", "kind": "bands",
                              "rois": sticker, "grid": {}})
shutil.copyfile(cal_path, cal_path + ".before_sticker")
with io.open(cal_path, "w", encoding="utf-8") as f:
    json.dump(cal, f, ensure_ascii=False, indent=2)
print("写入", cal_path)

# ---------------- roi.json（旧/命令行路径）
roi_path = os.path.join(ROOT, "config", "roi.json")
roi = json.load(io.open(roi_path, encoding="utf-8"))
print("roi.json 长边:")
roi["roi_long_sticker"] = expand_inboard(
    roi["roi_long_edges"], roi["roi_main_board"]["quad"], roi.get("rectified_size", (1300, 430)))
shutil.copyfile(roi_path, roi_path + ".before_sticker")
with io.open(roi_path, "w", encoding="utf-8") as f:
    json.dump(roi, f, ensure_ascii=False, indent=2)
print("写入", roi_path)

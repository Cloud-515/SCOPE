"""通用：从任意标注图提取描边方框，映射到参考底图坐标系，输出四边形。

用法: python tools/import_quads.py <标注图> [输出json] [最小边长] [最大边长]
"""
import json
import os
import sys

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"


def main() -> None:
    src = sys.argv[1]
    out_json = sys.argv[2] if len(sys.argv) > 2 else "config/imported_quads.json"
    min_side = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    max_side = int(sys.argv[4]) if len(sys.argv) > 4 else 140

    ann = cv2.imread(src)
    if ann is None:
        raise SystemExit(f"无法读取 {src}")
    print(f"标注图 {ann.shape[1]}x{ann.shape[0]}")

    b, g, r = cv2.split(ann.astype(np.int16))
    mask = (((r - b) > 40) & (r > 120)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (min_side <= w <= max_side and min_side <= h <= max_side):
            continue
        if not (0.4 < w / h < 2.5):
            continue
        boxes.append([x, y, w, h])
    print(f"检出框 {len(boxes)} 个: {boxes}")

    plate = cv2.imread(PLATE)
    orb = cv2.ORB_create(6000)
    ka, da = orb.detectAndCompute(cv2.cvtColor(ann, cv2.COLOR_BGR2GRAY), None)
    kp, dp = orb.detectAndCompute(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY), None)
    matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, dp),
                     key=lambda m: m.distance)[:1000]
    src_pts = np.float32([ka[m.queryIdx].pt for m in matches])
    dst_pts = np.float32([kp[m.trainIdx].pt for m in matches])
    H, inl = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0, maxIters=5000, confidence=0.999)
    print(f"ORB 匹配 {len(matches)}，内点 {0 if inl is None else int(inl.sum())}")
    if H is None:
        raise SystemExit("单应估计失败")

    out = []
    vis = plate.copy()
    for x, y, w, h in boxes:
        corners = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).reshape(-1, 1, 2)
        q = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        c = q.mean(axis=0)
        out.append({"quad": [[round(float(a), 1), round(float(b_), 1)] for a, b_ in q],
                    "center": [round(float(c[0]), 1), round(float(c[1]), 1)]})
        cv2.polylines(vis, [np.int32(q)], True, (0, 0, 255), 2)
        cv2.circle(vis, (int(c[0]), int(c[1])), 3, (0, 255, 0), -1)
    out.sort(key=lambda o: (o["center"][1], o["center"][0]))
    print("\n映射后的四角（参考帧坐标）：")
    for o in out:
        print(f"  中心 {o['center']}  四边形 {o['quad']}")

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    cv2.imwrite("frames/stable/imported_quads_vis.jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    print(f"写入 {out_json} 与 frames/stable/imported_quads_vis.jpg")


if __name__ == "__main__":
    main()

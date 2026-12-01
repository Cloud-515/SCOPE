"""把用户标注框映射到参考帧坐标系，输出贴合平面的四边形 ROI。

- 用 ORB + 单应把标注图（任意机位）配准到参考底图
- 每个标注框的四个角点经单应变换 -> 参考帧中的四边形（自动带透视/倾斜）
- 按 y 聚类成行，按 x 排序，输出 config/roi.json 需要的 roi_weld_rings
"""
import json
import os
import sys

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"
OUT_JSON = "config/rings_quads.json"
OUT_VIS = "frames/stable/rings_quads_vis.jpg"

ROW_TOL = 34          # 行聚类容差（参考帧像素）
Y_RANGE = (280, 820)  # 只保留工件区域的框


def main() -> None:
    ann_path = sys.argv[1]
    ann = cv2.imread(ann_path)
    ann_show = ann.copy()
    b, g, r = cv2.split(ann.astype(np.int16))
    red = (((r - b) > 40) & (r > 120)).astype(np.uint8) * 255
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (30 <= w <= 130 and 25 <= h <= 130):
            continue
        if not (0.55 < w / h < 1.8):
            continue
        raw.append([x, y, w, h])
    print(f"标注框 {len(raw)} 个")

    plate = cv2.imread(PLATE)
    ga = cv2.cvtColor(ann, cv2.COLOR_BGR2GRAY)
    gp = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(6000)
    ka, da = orb.detectAndCompute(ga, None)
    kp, dp = orb.detectAndCompute(gp, None)
    matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, dp),
                     key=lambda m: m.distance)[:1000]
    src = np.float32([ka[m.queryIdx].pt for m in matches])
    dst = np.float32([kp[m.trainIdx].pt for m in matches])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0, maxIters=5000, confidence=0.999)
    ninl = int(inl.sum()) if inl is not None else 0
    print(f"ORB 匹配 {len(matches)}，内点 {ninl}")
    if H is None or ninl < 50:
        raise SystemExit("单应不可靠")

    quads, centers = [], []
    for x, y, w, h in raw:
        corners = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).reshape(-1, 1, 2)
        q = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        cx, cy = q[:, 0].mean(), q[:, 1].mean()
        if not (Y_RANGE[0] <= cy <= Y_RANGE[1]):
            continue
        quads.append(q)
        centers.append((cx, cy))
        cv2.polylines(ann_show, [np.int32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])], True, (0, 255, 0), 2)

    centers = np.array(centers)
    print(f"落在工件区域的框 {len(quads)} 个")

    # 按 y 聚类成行
    order = np.argsort(centers[:, 1])
    rows, cur = [], []
    for i in order:
        if not cur:
            cur = [i]
            continue
        if centers[i, 1] - np.mean(centers[cur, 1]) < ROW_TOL:
            cur.append(i)
        else:
            rows.append(cur)
            cur = [i]
    if cur:
        rows.append(cur)

    print(f"\n聚成 {len(rows)} 行：")
    out_rows = []
    for ri, r in enumerate(rows):
        r = sorted(r, key=lambda i: centers[i, 0])
        xs = [round(float(centers[i, 0]), 1) for i in r]
        ys = [round(float(centers[i, 1]), 1) for i in r]
        print(f"  行{ri}: n={len(r):2d} y均值={np.mean(ys):6.1f} x={xs}")
        if len(xs) > 2:
            print(f"        间距={[round(b - a, 1) for a, b in zip(xs, xs[1:])]}")
        out_rows.append([{"rect_quad": quads[i].tolist(),
                          "center": [float(centers[i, 0]), float(centers[i, 1])]} for i in r])

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_rows, f, ensure_ascii=False, indent=2)

    vis = plate.copy()
    colors = [(0, 0, 255), (0, 200, 255), (0, 255, 0), (255, 0, 255), (255, 200, 0)]
    for ri, rq in enumerate(out_rows):
        for item in rq:
            q = np.int32(np.array(item["rect_quad"]))
            cv2.polylines(vis, [q], True, colors[ri % len(colors)], 2)
    cv2.putText(vis, f"rows={len(out_rows)} rings={sum(len(r) for r in out_rows)}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(OUT_VIS, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    for tag, (x0, w) in {"L": (150, 900), "R": (900, 900)}.items():
        cv2.imwrite(f"frames/stable/rings_quads_{tag}.jpg", vis[250:830, x0:x0 + w],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    cv2.imwrite("frames/stable/annotation_boxes.jpg", ann_show, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"\n写入 {OUT_JSON} 与 {OUT_VIS}")


if __name__ == "__main__":
    main()

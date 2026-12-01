"""从用户标注图中提取红框（焊环标注），并映射到参考底图坐标系。

用法: python tools/import_annotation.py <标注图路径>
"""
import json
import os
import sys

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"
OUT_JSON = "config/rings_from_annotation.json"
OUT_VIS = "frames/stable/annotation_mapped.jpg"


def main() -> None:
    ann_path = sys.argv[1]
    ann = cv2.imread(ann_path)
    if ann is None:
        raise SystemExit(f"无法读取 {ann_path}")
    print(f"标注图 {ann.shape[1]}x{ann.shape[0]}")

    # 1) 提取标注框（红/橙色描边）
    #    注意：cv2.contourArea 对“描边矩形”返回的是外框包围面积，因此不能用它判空心率。
    b, g, r = cv2.split(ann.astype(np.int16))
    red = (((r - b) > 40) & (r > 120)).astype(np.uint8) * 255
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (30 <= w <= 130 and 25 <= h <= 130):
            continue
        if not (0.55 < w / h < 1.8):
            continue
        boxes.append([x, y, w, h])
    print(f"检出标注框 {len(boxes)} 个")
    if len(boxes) < 10:
        raise SystemExit("标注框太少，检查阈值")

    # 2) 与参考底图做单应配准
    plate = cv2.imread(PLATE)
    ga = cv2.cvtColor(ann, cv2.COLOR_BGR2GRAY)
    gp = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(4000)
    ka, da = orb.detectAndCompute(ga, None)
    kp, dp = orb.detectAndCompute(gp, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(da, dp), key=lambda m: m.distance)[:800]
    src = np.float32([ka[m.queryIdx].pt for m in matches])
    dst = np.float32([kp[m.trainIdx].pt for m in matches])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0, maxIters=4000, confidence=0.999)
    print(f"ORB 匹配 {len(matches)}，单应内点 {int(inl.sum()) if inl is not None else 0}")
    if H is None:
        raise SystemExit("单应估计失败")

    # 3) 把红框中心映射到参考底图
    centers = np.float32([[x + w / 2, y + h / 2] for x, y, w, h in boxes]).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(centers, H).reshape(-1, 2)

    vis = plate.copy()
    for (mx, my) in mapped:
        cv2.circle(vis, (int(mx), int(my)), 4, (0, 255, 0), -1)
    for x, y, w, h in boxes:
        cv2.rectangle(ann, (x, y), (x + w, y + h), (255, 0, 0), 1)
    cv2.imwrite("frames/stable/annotation_boxes.jpg", ann, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # 4) 按行聚类输出
    order = np.argsort(mapped[:, 1])
    rows, cur = [], []
    for i in order:
        if not cur:
            cur = [i]
            continue
        if mapped[i, 1] - np.mean([mapped[j, 1] for j in cur]) < 60:
            cur.append(i)
        else:
            rows.append(cur)
            cur = [i]
    if cur:
        rows.append(cur)
    print(f"\n映射后聚类为 {len(rows)} 行：")
    out = []
    for ri, r in enumerate(rows):
        pts = mapped[r]
        pts = pts[np.argsort(pts[:, 0])]
        print(f"  行{ri}: n={len(pts)} y≈{pts[:,1].mean():6.1f} "
              f"x={[round(float(v),1) for v in pts[:,0]]}")
        if len(pts) > 2:
            print(f"        间距={[round(float(v),1) for v in np.diff(pts[:,0])]}")
        out.append(pts.tolist())

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    cv2.imwrite(OUT_VIS, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    for tag, (x0, w) in {"L": (150, 900), "R": (900, 900)}.items():
        cv2.imwrite(f"frames/stable/annotation_mapped_{tag}.jpg", vis[250:820, x0:x0 + w],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"\n写入 {OUT_JSON} 与 {OUT_VIS}")


if __name__ == "__main__":
    main()

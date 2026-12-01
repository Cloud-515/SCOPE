"""用 ORB 估计板面从 15s 到工作时刻的单应，并验证 CL01 环框映射。"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def read_frame(cap, t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * 30)))
    ok, f = cap.read()
    return f if ok else None


def main() -> None:
    d = json.load(open(os.path.join(ROOT, "config", "calib", "CL01.json"),
                       encoding="utf-8-sig"))
    groups = {g["name"]: g for g in d["groups"]}
    board = np.asarray(groups["main_board"]["rois"][0]["quad"], np.float32)
    rings = groups["weld_rings"]["rois"]
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    f15 = read_frame(cap, 15.0)
    g15 = cv2.cvtColor(f15, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=4000, fastThreshold=12)
    k15, d15 = orb.detectAndCompute(g15, None)
    # 只保留板面内的特征
    k15 = [k for k in k15 if cv2.pointPolygonTest(board, k.pt, False) >= 0]
    k15, d15 = orb.detectAndCompute(f15, None)
    keep = [i for i, k in enumerate(k15)
            if cv2.pointPolygonTest(board, k.pt, False) >= 0]
    k15 = [k15[i] for i in keep]
    d15 = d15[keep]
    print("ref keypoints on board", len(k15))
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    for tt in (18.0, 20.0, 26.4, 60.0):
        ft = read_frame(cap, tt)
        gt = cv2.cvtColor(ft, cv2.COLOR_BGR2GRAY)
        kt, dt = orb.detectAndCompute(gt, None)
        matches = bf.match(d15, dt)
        src = np.float32([k15[m.queryIdx].pt for m in matches])
        dst = np.float32([kt[m.trainIdx].pt for m in matches])
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if H is None:
            print(tt, "no H")
            continue
        n = int(mask.sum())
        # 把环中心映射过去，看与模块端子的对齐（仅可视化）
        vis = ft.copy()
        cv2.polylines(vis, [np.int32(board)], True, (0, 255, 255), 2)
        for r in rings:
            q = cv2.perspectiveTransform(
                np.asarray(r["quad"], np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
            row = int(r["extra"]["row"])
            cv2.polylines(vis, [np.int32(q)], True,
                          (0, 0, 255) if row % 2 == 0 else (0, 255, 0), 1)
        p = os.path.join(ROOT, "out", f"ring_H15_{int(tt * 10)}.jpg")
        cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(p)
        print(f"t={tt} inliers={n}/{len(matches)} -> {p}")
    cap.release()


if __name__ == "__main__":
    main()

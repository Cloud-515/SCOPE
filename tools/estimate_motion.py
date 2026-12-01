"""估计两帧之间的全局运动模型（平移 / 相似变换），并可视化校正后的残差。

输出：
- 相位相关得到的平移量
- ORB + RANSAC 得到的相似变换（含缩放/旋转）
- 校正后残差图，用于判断该模型是否够用
"""
import os
import sys
import cv2
import numpy as np

VIDEO = "参考视频.mp4"
OUT_DIR = "frames/align"
SCALE = 0.5  # 降采样以提高速度


def load_gray(cap, t, scale):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, f = cap.read()
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return g


def main() -> None:
    a_t, b_t = float(sys.argv[1]), float(sys.argv[2])
    cap = cv2.VideoCapture(VIDEO)
    a = load_gray(cap, a_t, SCALE)
    b = load_gray(cap, b_t, SCALE)
    cap.release()
    h, w = a.shape

    # 1) 相位相关（全图 + Hanning 窗抑制边界）
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
    print(f"[相位相关] 平移 dx={dx:.1f} dy={dy:.1f} (原图尺度 {dx/SCALE:.1f},{dy/SCALE:.1f}) 响应={resp:.3f}")

    # 2) ORB + RANSAC 相似变换
    orb = cv2.ORB_create(2000, scaleFactor=1.2, nlevels=8)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(da, db)
    matches = sorted(matches, key=lambda m: m.distance)[:400]
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    M, inliers = cv2.estimateAffinePartial2D(pb, pa, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    ninl = int(inliers.sum()) if inliers is not None else 0
    print(f"[ORB] 匹配 {len(matches)} 对，内点 {ninl}")
    if M is None:
        print("  ORB 估计失败")
        return
    sx = float(np.hypot(M[0, 0], M[1, 0]))
    ang = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    print(f"[ORB] 缩放={sx:.4f} 旋转={ang:.2f}° 平移=({M[0,2]:.1f},{M[1,2]:.1f}) (原图尺度 {M[0,2]/SCALE:.1f},{M[1,2]/SCALE:.1f})")

    # 3) 用相似变换把 b 校正到 a，看残差
    warp = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    diff = cv2.absdiff(a, warp)
    print(f"[残差] 相似变换校正后 平均绝对差={diff.mean():.2f} 显著差异像素占比={(diff>30).mean()*100:.2f}%")
    print(f"[残差] 未校正        平均绝对差={cv2.absdiff(a, b).mean():.2f} 显著差异像素占比={(cv2.absdiff(a,b)>30).mean()*100:.2f}%")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = np.zeros((h, w, 3), np.uint8)
    out[..., 2] = a
    out[..., 1] = warp
    cv2.imwrite(os.path.join(OUT_DIR, f"affine_{a_t:.1f}_{b_t:.1f}.jpg"), out,
                [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cv2.imwrite(os.path.join(OUT_DIR, f"resid_{a_t:.1f}_{b_t:.1f}.jpg"), diff * 3,
                [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"写入 {OUT_DIR}/affine_{a_t:.1f}_{b_t:.1f}.jpg 与 resid_*.jpg")


if __name__ == "__main__":
    main()

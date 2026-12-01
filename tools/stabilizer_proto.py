"""稳像原型：逐帧估计全局相似变换并累加到参考帧，评估可行性、精度与速度。

用法:
    python tools/stabilizer_proto.py            # 全片评估（打印速度与漂移统计）
    python tools/stabilizer_proto.py 6 0.4      # 以 t=6s 为参考帧，缩放 0.4
"""
import sys
import time
import cv2
import numpy as np

VIDEO = "参考视频.mp4"
TRACK_SCALE = 0.4          # 运动估计所用分辨率缩放
ORB_FEATURES = 1200
MAX_STEP = 6               # 单次估计允许的最大帧间隔


def sim_to_mat(s, ang_deg, tx, ty):
    a = np.deg2rad(ang_deg)
    c, si = np.cos(a) * s, np.sin(a) * s
    return np.array([[c, -si, tx], [si, c, ty]], dtype=np.float64)


def estimate_similarity(prev_pts, prev_desc, gray, orb, bf):
    kp, desc = orb.detectAndCompute(gray, None)
    if desc is None or len(kp) < 20 or prev_desc is None:
        return None, None, None, None, 0
    matches = bf.match(prev_desc, desc)
    if len(matches) < 12:
        return None, None, None, None, 0
    matches = sorted(matches, key=lambda m: m.distance)[:600]
    src = np.float32([prev_pts[m.queryIdx] for m in matches])
    dst = np.float32([kp[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                                         maxIters=2000, confidence=0.995)
    if M is None:
        return None, None, None, None, 0
    pts = np.float32([kp[m.trainIdx].pt for m in matches])
    return M, np.float32([kp[i].pt for i in range(len(kp))]), desc, pts, int(inl.sum())


def compose(M_prev_ref, M_cur_prev):
    """把 (cur<-prev) 与 (prev<-ref) 合成为 (cur<-ref)。"""
    Mp = np.vstack([M_prev_ref, [0, 0, 1]])
    Mc = np.vstack([M_cur_prev, [0, 0, 1]])
    return (Mc @ Mp)[:2]


def main() -> None:
    ref_t = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else TRACK_SCALE

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ref_t * fps))
    ref_frame = cap.read()[1]
    ref_gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)
    if scale != 1.0:
        ref_gray = cv2.resize(ref_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    orb = cv2.ORB_create(ORB_FEATURES)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    prev_gray = ref_gray
    prev_kp, prev_desc = orb.detectAndCompute(prev_gray, None)
    prev_pts = np.float32([k.pt for k in prev_kp])
    cum = np.array([[1.0, 0, 0], [0, 1.0, 0]])  # cur <- ref

    t_est, t_read, nframes, nfail = 0.0, 0.0, 0, 0
    scale_err, rot_err = [], []
    start_f = int(ref_t * fps) + 1
    for fi in range(start_f, n):
        t0 = time.perf_counter()
        ok, frame = cap.read()
        t1 = time.perf_counter()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale != 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        M, kp_pts, desc, _, ninl = estimate_similarity(prev_pts, prev_desc, gray, orb, bf)
        t2 = time.perf_counter()
        t_read += t1 - t0
        t_est += t2 - t1
        nframes += 1
        if M is None:
            nfail += 1
            prev_gray = gray
            prev_kp, prev_desc = orb.detectAndCompute(gray, None)
            prev_pts = np.float32([k.pt for k in prev_kp])
            continue
        cum = compose(cum, M)
        s = np.hypot(cum[0, 0], cum[1, 0])
        ang = np.degrees(np.arctan2(cum[1, 0], cum[0, 0]))
        scale_err.append(s)
        rot_err.append(ang)
        # 更新上一帧特征为当前帧（用当前帧检测结果做参考跟踪）
        prev_kp, prev_desc = orb.detectAndCompute(gray, None)
        prev_pts = np.float32([k.pt for k in prev_kp])
    cap.release()

    print(f"处理帧数 {nframes}，失败 {nfail}")
    print(f"平均读帧 {t_read / nframes * 1000:.2f} ms/帧，平均运动估计 {t_est / nframes * 1000:.2f} ms/帧")
    print(f"合计 {1000 / ((t_read + t_est) / nframes):.1f} FPS（不含检测与绘制）")
    if scale_err:
        se = np.array(scale_err)
        re = np.array(rot_err)
        print(f"累计缩放: 最小 {se.min():.4f} 最大 {se.max():.4f} 末值 {se[-1]:.4f}")
        print(f"累计旋转: 最小 {re.min():.2f}° 最大 {re.max():.2f}° 末值 {re[-1]:.2f}°")


if __name__ == "__main__":
    main()

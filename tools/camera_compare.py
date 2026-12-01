"""生成 1080p / 5MP / 8MP 等效像素的对比图（评审用，不做真实超分）。

说明：参考视频本身只有 1920x1080（2.07MP）。本脚本只能把同一块物理区域
按 5MP/8MP 的像素数重采样，用来直观展示“像素数/像素当量”的差异；
它**不能**凭空生成真实 5MP/8MP 相机才有的光学细节。图中会明确标注。
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.cjktext import TextRenderer  # noqa: E402


def read_frame(path: str, t: float):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"无法读取 {path} @ {t}s")
    return frame, fps


_TEXT = TextRenderer(size=24)


def put(img, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    """用 CJK 渲染器画文字；``org`` 仍按 OpenCV 的基线坐标传。"""
    size = max(12, int(round(26 * scale)))
    _TEXT.draw(img, text, (int(org[0]), int(org[1]) - size), color, size=size)


def resize_to_width(img, width, interp=cv2.INTER_CUBIC):
    h, w = img.shape[:2]
    return cv2.resize(img, (width, int(round(h * width / w))), interpolation=interp)


def main() -> None:
    video = sys.argv[1] if len(sys.argv) > 1 else "参考视频.mp4"
    t = float(sys.argv[2]) if len(sys.argv) > 2 else 26.4
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "out/_camera_compare"
    os.makedirs(out_dir, exist_ok=True)

    frame, fps = read_frame(video, t)
    h, w = frame.shape[:2]
    print(f"video={w}x{h} ({w*h/1e6:.2f} MP) fps={fps:.2f} t={t}")

    # 选一个有螺丝/端子/手部细节的区域。参考视频在 26.4s 时左上角
    # 端子块大约在 (250,310)-(410,430)，这里取包含多颗螺丝的较大块。
    # 若换视频，可改这两个数。
    cx, cy = 400, 430
    cw, ch = 460, 280
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    crop = frame[y0:y0 + ch, x0:x0 + cw].copy()
    print(f"crop=({x0},{y0},{cw},{ch})")

    # 5MP/8MP 的水平像素数。按同视场重采样到这些宽度，只增加像素数。
    sizes = {
        "1080p 1920x1080 (2.07MP)": (1920, 1080),
        "5MP 2448x2048 (5.01MP)": (2448, 2048),
        "8MP 4096x2160 (8.85MP)": (4096, 2160),
    }

    # ---------- 图1：同一物理区域，按各分辨率的“100% 像素”并排 ----------
    # 每块先按目标宽度 / 原图宽度缩放，再放到同一块画布上；像素数越多，
    # 100% 显示时尺寸越大。这是“像素预算”而不是“细节”。
    panels = []
    for label, (tw, th) in sizes.items():
        scale = tw / w
        # 保持 16:9 场景的纵横比，只提高水平/垂直像素数；不要拉伸成 4:3。
        sim = cv2.resize(frame, (tw, int(round(h * scale))),
                         interpolation=cv2.INTER_CUBIC)
        cx_s, cy_s = int(cx * scale), int(cy * scale)
        cw_s, ch_s = int(cw * scale), int(ch * scale)
        x0s = max(0, min(sim.shape[1] - cw_s, cx_s - cw_s // 2))
        y0s = max(0, min(sim.shape[0] - ch_s, cy_s - ch_s // 2))
        p = sim[y0s:y0s + ch_s, x0s:x0s + cw_s].copy()
        # 缩到统一展示宽度，保持“同一物理区域”可比；这会掩盖像素数差异，
        # 所以另出图2做 100% 像素网格。
        p = resize_to_width(p, 720, cv2.INTER_AREA)
        cv2.rectangle(p, (0, 0), (p.shape[1] - 1, 40), (0, 0, 0), -1)
        put(p, label, (10, 28), 0.7)
        panels.append(p)

    gap = 12
    H = max(p.shape[0] for p in panels)
    canvas = np.full((H + 90, sum(p.shape[1] for p in panels) + gap * (len(panels) - 1) + 24,
                      3), 24, np.uint8)
    put(canvas, f"同一物理区域，统一显示尺寸：把 1080p 上采样到 5MP/8MP 像素数",
        (12, 32), 0.8)
    put(canvas, "注意：5MP/8MP 面板的细节仍来自 1080p，放大不会产生真实光学细节；"
                "真实 5/8MP 相机会比这里更清楚。", (12, 64), 0.62, (180, 220, 255))
    x = 12
    for p in panels:
        canvas[78:78 + p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    p1 = os.path.join(out_dir, "compare_same_fov.png")
    cv2.imwrite(p1, canvas)
    print("wrote", p1)

    # ---------- 图2：100% 像素网格（同一个螺丝头，三种像素数） ----------
    # 取左上角螺丝附近的小块，按各分辨率重采样，再用最近邻放大到同样大的
    # 显示尺寸，让“每个像素有多大”可见。
    sx, sy, sw, sh = 250, 310, 160, 120
    sx = max(0, min(w - sw, sx))
    sy = max(0, min(h - sh, sy))
    small = frame[sy:sy + sh, sx:sx + sw].copy()
    tiles = []
    for label, (tw, th) in sizes.items():
        scale = tw / w
        # 先按目标分辨率重采样，再最近邻放大 6 倍看像素格
        sim = cv2.resize(small, (int(sw * scale), int(sh * scale)),
                         interpolation=cv2.INTER_CUBIC)
        sim = cv2.resize(sim, (sw * 3, sh * 3), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(sim, (0, 0), (sim.shape[1] - 1, 38), (0, 0, 0), -1)
        put(sim, label, (8, 27), 0.62)
        tiles.append(sim)
    gap = 10
    H = max(t.shape[0] for t in tiles)
    canvas2 = np.full((H + 88, sum(t.shape[1] for t in tiles) + gap * (len(tiles) - 1) + 20,
                       3), 24, np.uint8)
    put(canvas2, "同一螺丝区域，100% 像素网格（最近邻 3x 放大）", (10, 30), 0.8)
    put(canvas2, "5MP/8MP 面板像素更多，但每个像素仍是 1080p 插值出来的；"
                 "真实相机在该像素数下会保留更多边缘/间隙细节。", (10, 62), 0.58,
        (180, 220, 255))
    x = 10
    for t_ in tiles:
        canvas2[76:76 + t_.shape[0], x:x + t_.shape[1]] = t_
        x += t_.shape[1] + gap
    p2 = os.path.join(out_dir, "compare_pixel_grid.png")
    cv2.imwrite(p2, canvas2)
    print("wrote", p2)

    # ---------- 图2b：同一颗小螺丝，三种像素数的“像素格” ----------
    # 参考视频里左上角支架上的小螺丝约 10–12px；取 60x50 小块。
    sx, sy, sw, sh = 225, 355, 60, 50
    small = frame[sy:sy + sh, sx:sx + sw].copy()
    tiles = []
    for label, (tw, _th) in sizes.items():
        scale = tw / w
        src_w, src_h = int(round(sw * scale)), int(round(sh * scale))
        sim = cv2.resize(small, (src_w, src_h), interpolation=cv2.INTER_CUBIC)
        sim = cv2.resize(sim, (600, 500), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(sim, (0, 0), (sim.shape[1] - 1, 58), (0, 0, 0), -1)
        put(sim, label, (8, 24), 0.58)
        put(sim, f"源像素 {src_w}x{src_h}", (8, 50), 0.5, (180, 220, 255))
        tiles.append(sim)
    gap = 10
    canvas2b = np.full((500 + 92, 600 * 3 + gap * 2 + 20, 3), 24, np.uint8)
    put(canvas2b, "同一颗小螺丝（参考视频里约 10–12px）按三种像素数重采样后，"
                  "统一放大到 600x500", (10, 30), 0.7)
    put(canvas2b, "1080p 每格最粗，8MP 每格最细——但 5/8MP 的格子是插值出来的；"
                  "真实相机在同样像素数下会保留更多边缘细节。", (10, 62), 0.52,
        (180, 220, 255))
    x = 10
    for t_ in tiles:
        canvas2b[82:82 + t_.shape[0], x:x + t_.shape[1]] = t_
        x += t_.shape[1] + gap
    p2b = os.path.join(out_dir, "compare_screw_zoom.png")
    cv2.imwrite(p2b, canvas2b)
    print("wrote", p2b)

    # ---------- 图3：像素预算表（按 500mm 水平视场） ----------
    rows = []
    for label, (tw, th) in sizes.items():
        ppm = tw / 500.0  # px/mm @ 500mm FOV
        head = 10.0 * ppm
        gap_px = 0.5 * ppm
        rows.append((label, f"{ppm:.2f} px/mm", f"{head:.0f} px", f"{gap_px:.1f} px"))
    canvas3 = np.full((90 + 46 * (len(rows) + 1) + 80, 1080, 3), 24, np.uint8)
    put(canvas3, "像素预算：水平视场 500mm，螺丝头 10mm，浮起 0.5mm", (16, 34), 0.8)
    headers = ["分辨率", "像素当量", "螺丝头", "0.5mm 间隙投影"]
    xs = [30, 470, 700, 880]
    for x, s in zip(xs, headers):
        put(canvas3, s, (x, 88), 0.62, (200, 220, 255))
    for i, row in enumerate(rows):
        y = 88 + 46 * (i + 1)
        for x, s in zip(xs, row):
            put(canvas3, s, (x, y), 0.62)
    put(canvas3, "结论：500mm 视场下，1080p 只有 38px 螺丝头/1.9px 间隙；"
                 "5MP 约 49px/2.5px；8MP 约 82px/4.1px。", (16, 88 + 46 * (len(rows) + 1) + 30),
        0.58, (180, 255, 200))
    p3 = os.path.join(out_dir, "pixel_budget_500mm.png")
    cv2.imwrite(p3, canvas3)
    print("wrote", p3)


if __name__ == "__main__":
    main()

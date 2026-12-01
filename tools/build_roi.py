"""汇总生成最终 ROI 配置 config/roi.json。

- 焊环：来自用户标注图映射得到的四边形（补齐缺检的 2 个），按行/列编号
- 工件平面：由最外圈焊环外扩得到四边形（自动带透视）
- 四角 / 两长边：由工件平面四边形派生
所有 ROI 均为四边形（贴合实物平面），检测时统一透视矫正到正视图。
"""
import json
import math
import os
import sys

import cv2
import numpy as np

RINGS_JSON = "config/rings_quads.json"
OUT_JSON = "config/roi.json"
OUT_VIS = "frames/stable/roi_final_vis.jpg"
PLATE = "frames/stable/plate_t26.4_s1.jpg"

ROW_COUNT = 4
COL_COUNT = 13
RECT_W = 1300          # 透视矫正后的工件平面画布尺寸
RECT_H = 430


def interp_quad(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """在两个四边形之间插值（中心按 t 平移，形状按 1-t / t 混合）。"""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    c = ca * (1 - t) + cb * t
    shape = (a - ca) * (1 - t) + (b - cb) * t
    return shape + c


def fill_row(row: list, expect: int) -> list:
    """把某一行补齐到 expect 个：在相邻中心间距最大的空隙处插值。"""
    row = sorted(row, key=lambda it: it["center"][0])
    while len(row) < expect:
        centers = [it["center"][0] for it in row]
        gaps = [(centers[i + 1] - centers[i], i) for i in range(len(centers) - 1)]
        gaps.sort(reverse=True)
        _, i = gaps[0]
        a = np.array(row[i]["rect_quad"], dtype=np.float64)
        b = np.array(row[i + 1]["rect_quad"], dtype=np.float64)
        newq = interp_quad(a, b, 0.5)
        x = (centers[i] + centers[i + 1]) / 2
        y = (row[i]["center"][1] + row[i + 1]["center"][1]) / 2
        row.insert(i + 1, {"rect_quad": newq.tolist(), "center": [x, y], "filled": True})
    return row


def main() -> None:
    rows = json.load(open(RINGS_JSON, encoding="utf-8"))
    print(f"读入 {len(rows)} 行")

    rings = []
    for ri, row in enumerate(rows):
        row = fill_row(row, COL_COUNT)
        for ci, item in enumerate(row):
            q = np.array(item["rect_quad"], dtype=np.float64)
            rings.append({
                "row": ri, "col": ci,
                "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in q],
                "center": [round(item["center"][0], 1), round(item["center"][1], 1)],
                "synthesized": bool(item.get("filled", False)),
            })
    n_syn = sum(1 for r in rings if r["synthesized"])
    print(f"焊环总数 {len(rings)}（其中插值补全 {n_syn} 个）")

    # ---------------- 工件平面四边形：由最外圈焊环外扩
    first = np.array([r["quad"] for r in rings if r["row"] == 0])
    last = np.array([r["quad"] for r in rings if r["row"] == ROW_COUNT - 1])

    def outer_edge(quads, top=True):
        """取同排四边形中，上下边缘的极值点。"""
        pts = []
        for q in quads:
            ys = q[:, 1]
            idx = np.argsort(ys)[:2] if top else np.argsort(ys)[-2:]
            pts.extend(q[idx].tolist())
        return np.array(pts)

    top_pts = outer_edge(first, top=True)
    bot_pts = outer_edge(last, top=False)
    left_x = min(top_pts[:, 0].min(), bot_pts[:, 0].min())
    right_x = max(top_pts[:, 0].max(), bot_pts[:, 0].max())
    top_y_at = lambda x: float(np.interp(x, top_pts[np.argsort(top_pts[:, 0]), 0],
                                         top_pts[np.argsort(top_pts[:, 0]), 1]))
    bot_y_at = lambda x: float(np.interp(x, bot_pts[np.argsort(bot_pts[:, 0]), 0],
                                         bot_pts[np.argsort(bot_pts[:, 0]), 1]))
    # 外扩：上下各留出边缘余量
    m_top, m_bot = 30, 78
    m_left, m_right = 8, 70
    bx0, bx1 = left_x - m_left, right_x + m_right
    board = [
        [bx0, top_y_at(bx0 + m_left) - m_top],
        [bx1, top_y_at(bx1 - m_right) - m_top],
        [bx1, bot_y_at(bx1 - m_right) + m_bot],
        [bx0, bot_y_at(bx0 + m_left) + m_bot],
    ]
    print("工件平面四边形:", [[round(v, 1) for v in p] for p in board])

    bq = np.array(board, dtype=np.float64)

    def lerp_edge(p0, p1, a, b_):
        return (np.array(p0) * (1 - a) + np.array(p1) * a) * (1 - b_) + \
               (np.array(p0) * (1 - b_) + np.array(p1) * b_) * a

    def edge_band(top: bool, frac: float) -> list:
        """从工件平面上下边向内取一条带状四边形。"""
        tl, tr, br, bl = bq
        if top:
            p0, p1, q0, q1 = tl, tr, tr + (br - tr) * frac, tl + (bl - tl) * frac
        else:
            p0, p1 = bl, br
            q0, q1 = br + (tr - br) * frac, bl + (tl - bl) * frac
        return [p0.tolist(), p1.tolist(), q0.tolist(), q1.tolist()]

    long_edges = [
        {"name": "远长边", "quad": edge_band(True, 0.11)},
        {"name": "近长边", "quad": edge_band(False, 0.12)},
    ]

    # ---------------- 四角螺丝/垫片
    # 左下、右上取自用户标注图（经单应映射）；左上、右下按同一规律（模块端部同一列）补出。
    screw_quads = [
        # 左上（推测：与左下同一端部列，行0 高度）
        [[135.7, 347.0], [191.7, 347.0], [191.7, 403.0], [135.7, 403.0]],
        # 右上（标注实测）
        [[1684.5, 351.6], [1728.6, 352.0], [1729.5, 405.9], [1685.4, 405.5]],
        # 左下（标注实测）
        [[136.8, 532.9], [192.1, 533.4], [190.7, 578.4], [135.3, 577.9]],
        # 右下（推测：右端偏外，与标注图第 4 个框位置一致）
        [[1787.5, 742.2], [1839.5, 742.2], [1839.5, 794.2], [1787.5, 794.2]],
    ]
    corners = [{"name": n, "quad": q} for n, q in
               zip(["左上螺丝", "右上螺丝", "左下螺丝", "右下螺丝"], screw_quads)]

    roi = {
        "video": "参考视频.mp4",
        "reference_time": 26.4,
        "frame_size": [1920, 1080],
        "note": ("焊环 ROI 由用户标注图经单应映射得到，为贴合实物平面的四边形；"
                 "检测时将工件平面透视矫正为正视图，所有判定在矫正空间进行"),
        "rectified_size": [RECT_W, RECT_H],
        "roi_main_board": {"quad": [list(map(float, p)) for p in board]},
        "roi_corners": [{"name": c["name"], "quad": c["quad"]} for c in corners],
        "roi_long_edges": long_edges,
        "roi_weld_rings": rings,
        "grid": {"rows": ROW_COUNT, "cols": COL_COUNT},
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(roi, f, ensure_ascii=False, indent=2)
    print(f"写入 {OUT_JSON}")

    # ---------------- 可视化校验
    img = cv2.imread(PLATE)
    vis = img.copy()
    ov = vis.copy()
    cv2.fillPoly(ov, [np.int32(bq)], (255, 128, 0))
    for e in long_edges:
        cv2.fillPoly(ov, [np.int32(np.array(e["quad"]))], (0, 200, 255))
    for c in corners:
        cv2.fillPoly(ov, [np.int32(np.array(c["quad"]))], (255, 0, 255))
    vis = cv2.addWeighted(ov, 0.22, vis, 0.78, 0)

    cv2.polylines(vis, [np.int32(bq)], True, (255, 128, 0), 3)
    for e in long_edges:
        cv2.polylines(vis, [np.int32(np.array(e["quad"]))], True, (0, 200, 255), 3)
    for c in corners:
        cv2.polylines(vis, [np.int32(np.array(c["quad"]))], True, (255, 0, 255), 3)
    colors = [(0, 0, 255), (0, 165, 255), (0, 255, 0), (255, 0, 255)]
    for r in rings:
        q = np.int32(np.array(r["quad"]))
        col = (0, 255, 255) if r["synthesized"] else colors[r["row"] % 4]
        cv2.polylines(vis, [q], True, col, 2)
    cv2.putText(vis, f"rings={len(rings)}  rows={ROW_COUNT} cols={COL_COUNT}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(OUT_VIS, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    for tag, (x0, w) in {"L": (150, 900), "R": (900, 900)}.items():
        cv2.imwrite(f"frames/stable/roi_final_{tag}.jpg", vis[250:860, x0:x0 + w],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    print(f"写入 {OUT_VIS} 及左右半区校验图")


if __name__ == "__main__":
    main()

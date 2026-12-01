#!/usr/bin/env python
"""吸尘器候选框定图 + 人工填涂标注工具。

两种用法
--------
1. 生成框定图（默认）::

       python tools/vacuum_head_label.py --video 参考视频.mp4 \
           --start 68 --end 82 --samples 16 --per-frame 4 \
           --out out/vacuum_head_labels

   产物：
   - ``out/vacuum_head_labels/annotated/frame_XXXXXX.jpg``  原帧 + 候选框
   - ``out/vacuum_head_labels/crops/cand_XXXX.jpg``         每个候选的放大图
   - ``out/vacuum_head_labels/sheets/sheet_001.jpg``        4x3 编号框定图
   - ``out/vacuum_head_labels/candidates.json``             候选元数据

2. 打开框定图人工标注::

       python tools/vacuum_head_label.py --label \
           --out out/vacuum_head_labels

   操作：
   - 左键点候选：正确/错误切换；右键点候选：标为错误
   - ``s`` 保存 ``labels.json`` / ``labels.csv``
   - ``n`` / ``p`` 下一张/上一张框定图
   - ``u`` 撤销上一次点击
   - ``m`` 对当前候选打开“填涂蒙版”：左键画、右键擦、``[``/``]`` 调笔刷、
     ``c`` 清空、``s`` 保存、``q`` 返回
   - ``q`` 保存并退出

坐标/文件说明
-------------
- 候选坐标均为原始视频帧像素。
- 填涂蒙版按显示分辨率保存，``labels.json`` 里记录 ``mask_scale`` 和
  原始坐标下的 ``mask_bbox``，方便后续换算。
- 所有图片读写都走 ``cv2.imencode/imdecode``，兼容中文路径。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.vacuum_head import VacuumHeadDetector  # noqa: E402


SHEET_COLS = 4
SHEET_ROWS = 3
SHEET_TOP = 44
TILE_W = 320
TILE_H = 220
CROP_SIZE = 160
PER_SHEET = SHEET_COLS * SHEET_ROWS


# ------------------------------------------------------------------ 文件工具
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def imwrite_u(path: str, img: np.ndarray, quality: int = 92) -> bool:
    """兼容中文路径的图片写入。"""
    ext = os.path.splitext(path)[1].lower() or ".jpg"
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif ext == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    buf.tofile(path)
    return True


def imread_u(path: str) -> np.ndarray | None:
    """兼容中文路径的图片读取。"""
    if not os.path.isfile(path):
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imread_mask_u(path: str) -> np.ndarray | None:
    """兼容中文路径的灰度蒙版读取。"""
    if not os.path.isfile(path):
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


def frame_at(cap: cv2.VideoCapture, idx: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, frame = cap.read()
    return frame if ok else None


# ------------------------------------------------------------------ 画图工具
def crop_square(frame: np.ndarray, bbox, margin: float = 0.3,
                size: int = CROP_SIZE):
    """以 bbox 为中心裁一个带上下文的正方形，返回 (crop, (x0,y0,side))。"""
    H, W = frame.shape[:2]
    x, y, w, h = bbox
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(8.0, max(w, h) * (1.0 + 2.0 * margin))
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x1 = int(round(cx + side / 2.0))
    y1 = int(round(cy + side / 2.0))
    canvas = np.zeros((max(1, y1 - y0), max(1, x1 - x0), 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x1), min(H, y1)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return (cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA),
            (x0, y0, side))


def draw_on_crop(crop: np.ndarray, cand: dict,
                 x0: float, y0: float, side: float) -> None:
    """把候选框/胶带/管身/吸头/尖端画到候选裁剪图上。"""
    if side <= 1:
        return
    s = crop.shape[1] / float(side)
    for key, col, thick in (("bbox", (255, 255, 255), 2),
                            ("band_bbox", (0, 165, 255), 1),
                            ("tube_bbox", (255, 255, 0), 1),
                            ("head_bbox", (255, 0, 255), 1)):
        b = cand.get(key)
        if not b:
            continue
        bx = int((float(b[0]) - x0) * s)
        by = int((float(b[1]) - y0) * s)
        bw = max(1, int(float(b[2]) * s))
        bh = max(1, int(float(b[3]) * s))
        cv2.rectangle(crop, (bx, by), (bx + bw, by + bh), col, thick)
        if key == "head_bbox":
            cv2.putText(crop, "head(diag)", (bx, max(12, by - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1,
                        cv2.LINE_AA)
    tip = cand.get("tip")
    if tip:
        tx = int((float(tip[0]) - x0) * s)
        ty = int((float(tip[1]) - y0) * s)
        cv2.circle(crop, (tx, ty), 7, (0, 0, 255), 2)
        cv2.drawMarker(crop, (tx, ty), (0, 0, 255),
                       cv2.MARKER_CROSS, 18, 2)
        cv2.putText(crop, "TIP", (tx + 8, max(14, ty - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2,
                    cv2.LINE_AA)


def draw_candidate(frame: np.ndarray, cand: dict, color=(0, 255, 0)) -> None:
    """把候选框/管端/吸头尖画到原帧。"""
    x, y, w, h = [int(v) for v in cand["bbox"]]
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    for key, col in (("band_bbox", (0, 165, 255)),
                     ("tube_bbox", (255, 255, 0)),
                     ("head_bbox", (255, 0, 255))):
        b = cand.get(key)
        if not b:
            continue
        bx, by, bw, bh = [int(v) for v in b]
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), col, 1)
        if key == "head_bbox":
            cv2.putText(frame, "head(diag)", (bx, max(14, by - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1,
                        cv2.LINE_AA)
    tip = cand.get("tip")
    if tip:
        tx, ty = int(round(tip[0])), int(round(tip[1]))
        cv2.circle(frame, (tx, ty), 7, (0, 0, 255), 2)
        cv2.drawMarker(frame, (tx, ty), (0, 0, 255),
                       cv2.MARKER_CROSS, 20, 2)
        cv2.putText(frame, "TIP", (tx + 9, max(16, ty - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2,
                    cv2.LINE_AA)
    label = f"#{cand.get('cand_id', '?')} {cand.get('stage', '')} " \
            f"{float(cand.get('score', 0.0)):.2f}"
    cv2.putText(frame, label, (x, max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def render_sheet(cands: list[dict], labels: dict, sheet_no: int,
                 sheet_total: int, out_dir: str = "",
                 frame_size: list | tuple | None = None) -> np.ndarray:
    """把最多 12 个候选渲染成一张编号框定图。"""
    sheet = np.full((SHEET_TOP + SHEET_ROWS * TILE_H,
                     SHEET_COLS * TILE_W, 3), 28, np.uint8)
    cv2.putText(sheet,
                f"Sheet {sheet_no + 1}/{sheet_total}   "
                f"L-click: OK/NG toggle   R-click: NG   "
                f"[s]save [n]next [p]prev [u]undo [m]mask [t]tip [q]quit",
                (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(sheet,
                "white=candidate  orange=tape  cyan=tube  "
                "magenta=head(diag, may be wrong)  "
                "RED CROSS = FINAL TIP (judge this)",
                (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                (0, 255, 255), 1, cv2.LINE_AA)
    for i, cand in enumerate(cands[:PER_SHEET]):
        row, col = divmod(i, SHEET_COLS)
        ox = col * TILE_W
        oy = SHEET_TOP + row * TILE_H
        cid = str(cand.get("cand_id"))
        lab = labels.get(cid, {})
        label = lab.get("label", None)
        if label == 1:
            border = (0, 220, 0)
        elif label == 0:
            border = (0, 0, 220)
        else:
            border = (120, 120, 120)
        cv2.rectangle(sheet, (ox + 2, oy + 2),
                      (ox + TILE_W - 3, oy + TILE_H - 3), border, 2)
        crop = imread_u(os.path.join(out_dir, cand.get("crop", ""))) \
            if cand.get("crop") else None
        if crop is None:
            crop = np.full((CROP_SIZE, CROP_SIZE, 3), 60, np.uint8)
            cv2.putText(crop, "no crop", (30, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        else:
            crop = cv2.resize(crop, (CROP_SIZE, CROP_SIZE),
                              interpolation=cv2.INTER_AREA)
        # 已填涂的蒙版：按候选裁剪的同一坐标裁出来，红 overlay 画回候选图
        if lab.get("mask"):
            mask = imread_mask_u(os.path.join(out_dir, lab["mask"]))
            ctx = cand.get("crop_ctx")
            if mask is not None and ctx:
                if frame_size and (mask.shape[1] != int(frame_size[0]) or
                                   mask.shape[0] != int(frame_size[1])):
                    mask = cv2.resize(
                        mask, (int(frame_size[0]), int(frame_size[1])),
                        interpolation=cv2.INTER_NEAREST)
                x0, y0, side = [int(round(float(v))) for v in ctx]
                mcanvas = np.zeros((max(1, side), max(1, side)), np.uint8)
                sx0, sy0 = max(0, x0), max(0, y0)
                sx1 = min(mask.shape[1], x0 + side)
                sy1 = min(mask.shape[0], y0 + side)
                if sx1 > sx0 and sy1 > sy0:
                    mcanvas[sy0 - y0:sy1 - y0,
                            sx0 - x0:sx1 - x0] = mask[sy0:sy1, sx0:sx1]
                msmall = cv2.resize(mcanvas, (CROP_SIZE, CROP_SIZE),
                                    interpolation=cv2.INTER_NEAREST)
                if msmall.any():
                    red = np.zeros_like(crop)
                    red[msmall > 0] = (0, 0, 255)
                    crop = cv2.addWeighted(crop, 0.55, red, 0.45, 0)
        px = ox + 10
        py = oy + 30
        sheet[py:py + CROP_SIZE, px:px + CROP_SIZE] = crop
        mark = "OK" if label == 1 else ("NG" if label == 0 else "?")
        mcol = (0, 220, 0) if label == 1 else ((0, 0, 220) if label == 0
                                               else (180, 180, 180))
        cv2.putText(sheet, mark, (px, oy + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, mcol, 2, cv2.LINE_AA)
        tip = cand.get("tip")
        tip_txt = ("-" if not tip else
                   f"{float(tip[0]):.0f},{float(tip[1]):.0f}")
        f = cand.get("features") or {}
        tid = f.get("template_id", "-")
        ts = f.get("template_score")
        tpl_txt = f"tpl={tid}" + (f" {float(ts):.2f}" if ts is not None else "")
        lines = [
            f"#{cid}  {cand.get('stage', '')}",
            f"score={float(cand.get('score', 0)):.2f}  "
            f"src={cand.get('source', '')}",
            f"f={cand.get('frame', cand.get('frame_idx', 0))}  "
            f"t={float(cand.get('t', 0)):.2f}s",
            f"tip={tip_txt}",
            tpl_txt,
            f"mask={'Y' if lab.get('mask') else '-'}  "
            f"tipL={'Y' if lab.get('tip_label') else '-'}",
        ]
        tx = ox + 180
        ty = oy + 42
        for j, text in enumerate(lines):
            cv2.putText(sheet, text, (tx, ty + j * 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (210, 210, 210), 1, cv2.LINE_AA)
    return sheet


# ------------------------------------------------------------------ 生成框定图
def make_sheets(args) -> int:
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"打不开视频：{args.video}")
        return 2
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n <= 0:
        print("视频帧数无效")
        cap.release()
        return 2
    start = int(max(0.0, args.start) * fps)
    end = int(args.end * fps) if args.end > 0 else n - 1
    start = min(start, n - 1)
    end = min(max(start, end), n - 1)
    count = max(1, int(args.samples))
    idxs = sorted(set(int(v) for v in np.linspace(start, end, count)))
    out = os.path.abspath(args.out)
    ensure_dir(out)
    for sub in ("annotated", "crops", "sheets", "masks"):
        ensure_dir(os.path.join(out, sub))

    det = VacuumHeadDetector(params=json.loads(args.params)
                             if args.params else None)
    records: list[dict] = []
    next_id = 1
    frame_size = None
    print(f"视频 {args.video}  {fps:.2f}fps  {n}帧  采样 {len(idxs)} 帧")
    for k, idx in enumerate(idxs):
        frame = frame_at(cap, idx)
        if frame is None:
            continue
        if frame_size is None:
            frame_size = [int(frame.shape[1]), int(frame.shape[0])]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cands = det.candidates(frame, hsv, gray, t=idx / fps,
                               frame_idx=idx, include_rejects=True,
                               refine=True)
        cands = cands[:max(1, int(args.per_frame))]
        if not cands:
            print(f"  {k + 1}/{len(idxs)} f={idx} t={idx / fps:.2f}s 无候选")
            continue
        vis = frame.copy()
        for cand in cands:
            cand.cand_id = next_id
            rec = cand.to_dict()
            rec["frame"] = int(idx)
            color = ((0, 220, 0) if rec["stage"] == "head"
                     else ((0, 200, 220) if rec["stage"] == "tube"
                           else (0, 120, 220)))
            draw_candidate(vis, rec, color)
            crop, ctx = crop_square(frame, rec["bbox"], margin=0.35,
                                    size=CROP_SIZE)
            draw_on_crop(crop, rec, *ctx)
            rec["crop_ctx"] = [int(round(float(v))) for v in ctx]
            crop_rel = os.path.join("crops", f"cand_{next_id:04d}.jpg")
            imwrite_u(os.path.join(out, crop_rel), crop)
            rec["crop"] = crop_rel
            records.append(rec)
            next_id += 1
        ann_rel = os.path.join("annotated", f"frame_{idx:06d}.jpg")
        imwrite_u(os.path.join(out, ann_rel), vis)
        print(f"  {k + 1}/{len(idxs)} f={idx} t={idx / fps:.2f}s "
              f"候选 {len(cands)}")

    # ---- 分组成框定图
    for i, rec in enumerate(records):
        rec["sheet"] = i // PER_SHEET + 1
        rec["tile"] = i % PER_SHEET + 1
    total = max(1, (len(records) + PER_SHEET - 1) // PER_SHEET)
    for s in range(total):
        chunk = records[s * PER_SHEET:(s + 1) * PER_SHEET]
        if not chunk:
            continue
        sheet = render_sheet(chunk, {}, s, total, out, frame_size)
        imwrite_u(os.path.join(out, "sheets", f"sheet_{s + 1:03d}.jpg"), sheet)
    meta = {
        "video": os.path.abspath(args.video),
        "fps": fps,
        "frame_count": n,
        "frame_size": frame_size,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
        "sheets": total,
        "candidates": records,
    }
    with open(os.path.join(out, "candidates.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    cap.release()
    print(f"\n完成：{len(records)} 个候选，{total} 张框定图")
    print(f"框定图：{os.path.join(out, 'sheets')}")
    print(f"标注命令：python tools/vacuum_head_label.py --label --out {out}")
    return 0


# ------------------------------------------------------------------ 标注模式
class Labeler:
    def __init__(self, out: str) -> None:
        self.out = os.path.abspath(out)
        meta_path = os.path.join(self.out, "candidates.json")
        if not os.path.isfile(meta_path):
            raise SystemExit(f"缺少 {meta_path}，请先不带 --label 生成框定图")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.video = self.meta.get("video", "")
        self.fps = float(self.meta.get("fps", 30.0))
        self.cands = list(self.meta.get("candidates", []))
        self.sheets: dict[int, list[dict]] = {}
        for c in self.cands:
            self.sheets.setdefault(int(c.get("sheet", 1)), []).append(c)
        self.sheet_ids = sorted(self.sheets.keys())
        if not self.sheet_ids:
            raise SystemExit("candidates.json 里没有候选")
        self.si = 0
        self.labels: dict[str, dict] = {}
        self._load_labels()
        self.last_sel: dict | None = None
        self.hover_cand: dict | None = None
        self.undo: list[tuple[str, str, object]] = []
        self.win = "vacuum_head_label"
        cv2.namedWindow(self.win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.win, self._on_mouse)

    # ---- 持久化
    def _labels_path(self) -> str:
        return os.path.join(self.out, "labels.json")

    def _load_labels(self) -> None:
        path = self._labels_path()
        if not os.path.isfile(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.labels = dict(data.get("labels", {}))
        except Exception:
            self.labels = {}

    def save(self) -> None:
        data = {
            "video": self.video,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "labels": self.labels,
        }
        with open(self._labels_path(), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        by_id = {str(c.get("cand_id")): c for c in self.cands}
        with open(os.path.join(self.out, "labels.csv"), "w", newline="",
                  encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["cand_id", "label", "frame", "t", "stage",
                             "score", "x", "y", "w", "h", "mask",
                             "tip_x", "tip_y"])
            for cid, lab in sorted(self.labels.items(),
                                   key=lambda kv: int(kv[0])):
                c = by_id.get(cid, {})
                b = c.get("bbox", [0, 0, 0, 0])
                tl = lab.get("tip_label") or [None, None]
                writer.writerow([cid, lab.get("label", ""),
                                 c.get("frame", ""), c.get("t", ""),
                                 c.get("stage", ""), c.get("score", ""),
                                 b[0], b[1], b[2], b[3],
                                 lab.get("mask", ""),
                                 tl[0] if len(tl) > 0 else None,
                                 tl[1] if len(tl) > 1 else None])
        print(f"已保存 {len(self.labels)} 条标注 -> {self._labels_path()}")

    # ---- 当前 sheet
    def _sheet_cands(self) -> list[dict]:
        sid = self.sheet_ids[self.si]
        return self.sheets.get(sid, [])

    def redraw(self) -> None:
        sheet = render_sheet(self._sheet_cands(), self.labels, self.si,
                             len(self.sheet_ids), self.out,
                             self.meta.get("frame_size"))
        cv2.imshow(self.win, sheet)

    def _hit(self, x: int, y: int) -> dict | None:
        if y < SHEET_TOP:
            return None
        col = x // TILE_W
        row = (y - SHEET_TOP) // TILE_H
        if not (0 <= col < SHEET_COLS and 0 <= row < SHEET_ROWS):
            return None
        i = int(row * SHEET_COLS + col)
        cands = self._sheet_cands()
        return cands[i] if i < len(cands) else None

    def _on_mouse(self, event, x, y, flags, param) -> None:
        if event == cv2.EVENT_MOUSEMOVE:
            self.hover_cand = self._hit(int(x), int(y))
            return
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            return
        cand = self._hit(int(x), int(y))
        if cand is None:
            return
        cid = str(cand.get("cand_id"))
        old = self.labels.get(cid, {}).get("label", None)
        if event == cv2.EVENT_LBUTTONDOWN:
            new = 0 if old == 1 else 1
        else:
            new = 0
        self.undo.append((cid, "label", old))
        self.labels.setdefault(cid, {})
        self.labels[cid]["label"] = new
        self.labels[cid]["cand_id"] = cand.get("cand_id")
        self.labels[cid]["frame"] = cand.get("frame", cand.get("frame_idx"))
        self.labels[cid]["t"] = cand.get("t")
        self.labels[cid]["bbox"] = cand.get("bbox")
        self.labels[cid]["stage"] = cand.get("stage")
        self.labels[cid]["score"] = cand.get("score")
        self.last_sel = cand
        self.redraw()

    # ---- 填涂蒙版
    def paint_mask(self) -> None:
        cand = self.last_sel
        if cand is None:
            print("先点一个候选，再按 m 填涂")
            return
        cap = cv2.VideoCapture(self.video)
        if not cap.isOpened():
            print(f"打不开视频：{self.video}")
            return
        idx = int(cand.get("frame", cand.get("frame_idx", 0)))
        frame = frame_at(cap, idx)
        cap.release()
        if frame is None:
            print("取帧失败")
            return
        H, W = frame.shape[:2]
        scale = min(1280.0 / W, 720.0 / H, 1.0)
        disp = cv2.resize(frame, (int(W * scale), int(H * scale)),
                          interpolation=cv2.INTER_AREA)
        mask = np.zeros(disp.shape[:2], np.uint8)
        # 重新打开同一个候选时，把上次保存的蒙版读回来，避免“红色区域消失”
        cid0 = str(cand.get("cand_id"))
        saved_mask = self.labels.get(cid0, {}).get("mask")
        if saved_mask:
            sm = imread_mask_u(os.path.join(self.out, saved_mask))
            if sm is not None:
                if sm.shape[:2] != disp.shape[:2]:
                    sm = cv2.resize(sm, (disp.shape[1], disp.shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
                mask[:] = sm
        state = {"drawing": False, "erase": False, "brush": 18,
                 "last": None}
        win = "paint_mask"

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                state["drawing"] = True
                state["erase"] = False
                state["last"] = (x, y)
            elif event == cv2.EVENT_RBUTTONDOWN:
                state["drawing"] = True
                state["erase"] = True
                state["last"] = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
                p0 = state["last"] or (x, y)
                color = 0 if state["erase"] else 255
                cv2.line(mask, p0, (x, y), color, state["brush"] * 2,
                         cv2.LINE_AA)
                cv2.circle(mask, (x, y), state["brush"], color, -1,
                           cv2.LINE_AA)
                state["last"] = (x, y)
            elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
                state["drawing"] = False
                state["last"] = None

        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, on_mouse)
        print("填涂：左键画 右键擦  [/]笔刷  c清空  s保存  q返回")
        while True:
            vis = disp.copy()
            tint = vis.copy()
            tint[mask > 0] = (0, 0, 255)
            vis = cv2.addWeighted(vis, 0.65, tint, 0.35, 0)
            # 候选框/尖端参考
            b = cand.get("bbox")
            if b:
                bx, by, bw, bh = [int(v * scale) for v in b]
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh),
                              (0, 255, 0), 2)
            tip = cand.get("tip")
            if tip:
                tx, ty = int(tip[0] * scale), int(tip[1] * scale)
                cv2.circle(vis, (tx, ty), 5, (0, 255, 0), 2)
            cv2.putText(vis,
                        f"brush={state['brush']}  red=paint  "
                        f"[ / ] size  c clear  s save  q back",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(win, vis)
            k = cv2.waitKey(20) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord("["):
                state["brush"] = max(3, state["brush"] - 3)
            elif k == ord("]"):
                state["brush"] = min(80, state["brush"] + 3)
            elif k == ord("c"):
                mask[:] = 0
            elif k == ord("s"):
                cid = str(cand.get("cand_id"))
                mask_rel = os.path.join("masks", f"cand_{int(cand.get('cand_id', 0)):04d}_mask.png")
                ov_rel = os.path.join("masks", f"cand_{int(cand.get('cand_id', 0)):04d}_overlay.jpg")
                ensure_dir(os.path.join(self.out, "masks"))
                imwrite_u(os.path.join(self.out, mask_rel), mask)
                imwrite_u(os.path.join(self.out, ov_rel), vis)
                ys, xs = np.nonzero(mask)
                if len(xs):
                    x0, x1 = float(xs.min()) / scale, float(xs.max() + 1) / scale
                    y0, y1 = float(ys.min()) / scale, float(ys.max() + 1) / scale
                    mb = [x0, y0, x1 - x0, y1 - y0]
                    area = int((mask > 0).sum()) / (scale * scale)
                else:
                    mb, area = None, 0
                self.labels.setdefault(cid, {})
                self.labels[cid].update({
                    "mask": mask_rel, "overlay": ov_rel,
                    "mask_scale": float(scale),
                    "mask_bbox": mb, "mask_area": int(area),
                })
                self.save()
                print(f"蒙版已保存：{mask_rel}")
        cv2.destroyWindow(win)

    # ---- 尖端真值点选（吸嘴与板面接触点）
    def pick_tip(self) -> None:
        cand = self.last_sel
        if cand is None:
            print("先点一个候选，再按 t 点尖端")
            return
        cap = cv2.VideoCapture(self.video)
        if not cap.isOpened():
            print(f"打不开视频：{self.video}")
            return
        idx = int(cand.get("frame", cand.get("frame_idx", 0)))
        frame = frame_at(cap, idx)
        cap.release()
        if frame is None:
            print("取帧失败")
            return
        H, W = frame.shape[:2]
        scale = min(1280.0 / W, 720.0 / H, 1.0)
        disp = cv2.resize(frame, (int(W * scale), int(H * scale)),
                          interpolation=cv2.INTER_AREA)
        cid = str(cand.get("cand_id"))
        old = self.labels.get(cid, {}).get("tip_label")
        state = {"pt": None}
        if old and len(old) >= 2:
            state["pt"] = (int(round(float(old[0]) * scale)),
                           int(round(float(old[1]) * scale)))
        win = "pick_tip"

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                state["pt"] = (int(x), int(y))

        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, on_mouse)
        print("点吸嘴接触点：左键取点  s保存  c清除  q返回")
        while True:
            vis = disp.copy()
            b = cand.get("bbox")
            if b:
                bx, by, bw, bh = [int(float(v) * scale) for v in b]
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh),
                              (0, 255, 0), 2)
            tip = cand.get("tip")
            if tip:
                tx, ty = int(float(tip[0]) * scale), int(float(tip[1]) * scale)
                cv2.circle(vis, (tx, ty), 6, (0, 255, 255), 2)
                cv2.putText(vis, "det", (tx + 8, ty - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 255), 1, cv2.LINE_AA)
            if state["pt"] is not None:
                px, py = state["pt"]
                cv2.drawMarker(vis, (px, py), (0, 0, 255),
                               cv2.MARKER_CROSS, 22, 2)
                cv2.putText(vis, f"tip=({px / scale:.0f},{py / scale:.0f})",
                            (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(vis,
                        "L-click nozzle contact  s save  c clear  q back",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(win, vis)
            k = cv2.waitKey(20) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord("c"):
                state["pt"] = None
            elif k == ord("s") and state["pt"] is not None:
                px, py = state["pt"]
                self.labels.setdefault(cid, {})
                self.labels[cid].update({
                    "tip_label": [float(px) / scale, float(py) / scale],
                    "tip_label_scale": float(scale),
                    "tip_label_frame": int(idx),
                    "tip_label_t": cand.get("t"),
                })
                self.save()
                print(f"尖端真值已保存：{cid} -> "
                      f"{self.labels[cid]['tip_label']}")
        cv2.destroyWindow(win)

    # ---- 主循环
    def run(self) -> int:
        self.redraw()
        print("左键=正确/错误切换，右键=错误；s保存 n下一张 p上一张 "
              "u撤销 m填涂 t点尖端 q退出")
        while True:
            k = cv2.waitKey(30) & 0xFF
            if k in (27, ord("q")):
                self.save()
                break
            if k == ord("s"):
                self.save()
            elif k == ord("n"):
                self.si = min(len(self.sheet_ids) - 1, self.si + 1)
                self.redraw()
            elif k == ord("p"):
                self.si = max(0, self.si - 1)
                self.redraw()
            elif k == ord("u") and self.undo:
                cid, _key, old = self.undo.pop()
                if old is None:
                    self.labels.get(cid, {}).pop("label", None)
                else:
                    self.labels.setdefault(cid, {})["label"] = old
                self.redraw()
            elif k == ord("t"):
                if self.hover_cand is not None:
                    self.last_sel = self.hover_cand
                self.pick_tip()
                self.redraw()
            elif k == ord("m"):
                self.paint_mask()
                self.redraw()
        cv2.destroyAllWindows()
        return 0


# ------------------------------------------------------------------ CLI
def main() -> int:
    ap = argparse.ArgumentParser(description="吸尘器候选框定图 + 人工填涂标注")
    ap.add_argument("--video", default="", help="输入视频（生成框定图时必填）")
    ap.add_argument("--start", type=float, default=0.0, help="起始秒")
    ap.add_argument("--end", type=float, default=-1.0,
                    help="结束秒；-1=到视频末尾")
    ap.add_argument("--samples", type=int, default=16,
                    help="抽多少帧（默认16）")
    ap.add_argument("--per-frame", type=int, default=4,
                    help="每帧最多保留几个候选（默认4）")
    ap.add_argument("--out", default="out/vacuum_head_labels",
                    help="输出目录")
    ap.add_argument("--params", default="",
                    help="可选 JSON 参数覆盖，例如 '{\"band_area_min\":200}'")
    ap.add_argument("--label", action="store_true",
                    help="打开已有框定图进行人工标注")
    args = ap.parse_args()
    if args.label:
        return Labeler(args.out).run()
    if not args.video:
        ap.error("生成框定图需要 --video")
    return make_sheets(args)


if __name__ == "__main__":
    raise SystemExit(main())

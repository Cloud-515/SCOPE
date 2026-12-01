#!/usr/bin/env python
"""黄金集录制器：用生产同一条 EnginePipeline 跑视频，逐帧写 JSONL。

用法：
    python tools/golden_record.py --case ref_full --video 参考视频.mp4
    python tools/golden_record.py --case ref_0_900 --video 参考视频.mp4 \
        --start 0 --limit 900 --overwrite

输出：
    tests/golden/<case>/manifest.json
    tests/golden/<case>/baseline.jsonl

注意：
* 每一帧必须先 ``pipe.track(frame)`` 再 ``pipe.detect``；漏掉会让矫正图退化，
  制造一整类假故障。脚本内置了运动/单位阵自检。
* 本工具只读生产代码，不修改任何判据或配置。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))

from app.services.engine import EnginePipeline  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402

_RING_CODES = {"idle": "0", "contact": "1", "verify": "2", "marked": "3",
               "preink": "4"}


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            data = fh.read(chunk)
            if not data:
                break
            digest.update(data)
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    try:
        return _sha256(path)
    except OSError:
        return ""


def _step_row(stat) -> dict:
    """StepRuntime -> 稳定的 JSON 字段（只取对拍需要的）。"""
    return {
        "status": str(getattr(stat, "status", "") or ""),
        "progress": round(float(getattr(stat, "progress", 0.0) or 0.0), 4),
        "done": bool(getattr(stat, "done", False)),
        "done_at": round(float(getattr(stat, "done_at", 0.0) or 0.0), 3),
        "started_at": round(float(getattr(stat, "started_at", -1.0) or -1.0), 3),
        "late": bool(getattr(stat, "late", False)),
        "tolerated": bool(getattr(stat, "tolerated", False)),
        "forced": bool(getattr(stat, "forced", False)),
        "manual": bool(getattr(stat, "manual", False)),
    }


def _bits(items, attr: str) -> str:
    return "".join("1" if bool(getattr(x, attr, False)) else "0" for x in items)


def _items_row(pipe) -> dict:
    """把各检测器的逐点/逐格状态压成短字符串，便于对拍与落盘。"""
    core = pipe.pipe
    out: dict = {}
    weld = getattr(core, "weld", None)
    if weld is not None and getattr(weld, "states", None):
        out["rings"] = _bits(weld.states, "marked")
        out["ring_state"] = "".join(
            _RING_CODES.get(str(getattr(s, "state", "")), "9")
            for s in weld.states)
    sticker = getattr(core, "sticker", None)
    if sticker is not None and getattr(sticker, "states", None):
        out["sticker_done"] = _bits(sticker.states, "done")
        out["sticker_present"] = _bits(sticker.states, "present")
    vacuum = getattr(core, "vacuum", None)
    if vacuum is not None:
        out["vac_cov"] = round(float(getattr(vacuum, "coverage", 0.0) or 0.0), 4)
        out["vac_passed"] = int(getattr(vacuum, "passed_count", 0) or 0)
        out["vac_valid"] = int(getattr(vacuum, "valid_count", 0) or 0)
    return out


def _detect_items(det: dict) -> dict:
    """检测结果里的角位/长边完成位；没有就返回空。"""
    out: dict = {}
    corners = det.get("corners") or []
    if corners:
        out["corners_done"] = _bits(corners, "done")
    edges = det.get("edges") or []
    if edges:
        out["edges_done"] = _bits(edges, "done")
    return out


def _build_pipe(store: ConfigStore, args) -> EnginePipeline:
    station = copy.deepcopy(store.load_station(args.station))
    recipe = store.load_recipe(args.recipe)
    calib = store.load_calibration(args.calib)
    video = str(Path(args.video).resolve())
    # 黄金集只跑单视角：把工位折叠成一台文件源相机，不改磁盘配置。
    station.cameras = []
    station.camera.source = "file"
    station.camera.rtsp = ""
    station.camera.fallback_file = video
    station.camera.enabled = True
    station.camera.required = True
    station.camera.id = "CAM1"
    return EnginePipeline(station, recipe, calib, hud_flags={})


def _track_check(pipe, frame, prev_gray, motion, streak: int) -> int:
    """运动明显但 frame_to_ref 始终是单位阵 -> track() 没生效，直接报错。"""
    gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
    if prev_gray is not None:
        cur_motion = float(cv2.absdiff(gray, prev_gray).mean())
    else:
        cur_motion = 0.0
    prev_gray = gray
    m = pipe.pipe.tracker.frame_to_ref_matrix()
    identity = np.allclose(np.asarray(m, dtype=np.float64), np.eye(3),
                           atol=1e-6)
    if cur_motion >= float(motion) and identity:
        streak += 1
    else:
        streak = 0
    if streak >= 30:
        raise RuntimeError(
            "检测到明显运动但 frame_to_ref 仍为单位阵：track() 可能没有生效。"
            "黄金集基线不可信，已中止。")
    return streak


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True, help="黄金集名称，如 ref_full")
    ap.add_argument("--video", required=True, help="输入视频路径")
    ap.add_argument("--out", default="", help="输出目录；默认 tests/golden/<case>")
    ap.add_argument("--station", default="ST01")
    ap.add_argument("--recipe", default="RP01")
    ap.add_argument("--calib", default="CL01")
    ap.add_argument("--start", type=int, default=0, help="起始帧")
    ap.add_argument("--limit", type=int, default=0, help="最多处理帧数；0=全部")
    ap.add_argument("--stride", type=int, default=1, help="每 N 帧写一行")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已有基线")
    ap.add_argument("--no-items", action="store_true", help="不记录焊环/角位/长边/吸尘状态")
    ap.add_argument("--motion", type=float, default=1.0,
                    help="track 自检的运动阈值（灰度差均值）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    video = Path(args.video)
    if not video.is_file():
        print(f"视频不存在：{video}", file=sys.stderr)
        return 2
    out_dir = Path(args.out) if args.out else ROOT / "tests" / "golden" / args.case
    jsonl_path = out_dir / "baseline.jsonl"
    manifest_path = out_dir / "manifest.json"
    if (jsonl_path.exists() or manifest_path.exists()) and not args.overwrite:
        print(f"输出已存在：{out_dir}；加 --overwrite 才覆盖", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    store = ConfigStore(str(ROOT / "config"))
    station_obj = store.load_station(args.station)
    recipe_obj = store.load_recipe(args.recipe)
    calib_obj = store.load_calibration(args.calib)
    pipe = _build_pipe(store, args)
    fps = float(getattr(pipe.pipe, "fps", 0.0) or 0.0)
    total = int(getattr(pipe.pipe, "total", 0) or 0)

    start = max(0, int(args.start))
    # 必须无条件 seek：EnginePipeline 构造时会先跳到标定参考帧（默认 15s），
    # 不重置就会从参考帧开始读、却把帧号标成 0，整份基线时间轴错位。
    pipe.seek(start)
    try:
        pos = float(pipe.pipe.cap.get(cv2.CAP_PROP_POS_FRAMES))
        if abs(pos - start) > 2.0:
            print(f"警告：seek({start}) 后实际位置 {pos:.0f}", file=sys.stderr)
    except Exception:
        pass
    limit = max(0, int(args.limit))
    stride = max(1, int(args.stride))

    rows = 0
    read_frames = 0
    idx = start
    t0 = time.perf_counter()
    prev_gray = None
    streak = 0
    last_print = 0.0
    try:
        with open(jsonl_path, "w", encoding="utf-8", newline="\n") as out:
            while True:
                ok, frame = pipe.read()
                if not ok:
                    break
                read_frames += 1
                if fps <= 0:
                    fps = 30.0
                t = idx / fps
                pipe.track(frame)
                det = pipe.detect(frame, t)
                streak = _track_check(pipe, frame, prev_gray, args.motion, streak)
                prev_gray = cv2.cvtColor(
                    cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)

                if idx % stride == 0:
                    state = det.get("state")
                    row = {
                        "frame": int(idx),
                        "t": round(float(t), 4),
                        "current": str(getattr(state, "current", "") or "") if state else "",
                        "finished": bool(getattr(state, "finished", False)) if state else False,
                        "cycle_time": round(float(getattr(state, "cycle_time", 0.0) or 0.0), 3) if state else 0.0,
                        "steps": ({str(k): _step_row(v)
                                   for k, v in (getattr(state, "steps", {}) or {}).items()}
                                  if state else {}),
                    }
                    if not args.no_items:
                        items = _items_row(pipe)
                        items.update(_detect_items(det))
                        row["items"] = items
                    out.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                         separators=(",", ":")) + "\n")
                    rows += 1
                idx += 1
                if limit and (idx - start) >= limit:
                    break
                if not args.quiet and t - last_print >= 10.0:
                    last_print = t
                    print(f"  {t:6.1f}s  frame {idx}"
                          f"{f'/{total}' if total else ''}  rows={rows}",
                          flush=True)
    finally:
        try:
            pipe.pipe.cap.release()
        except Exception:
            pass

    elapsed = time.perf_counter() - t0
    size = tuple(getattr(pipe.pipe, "size", (0, 0)) or (0, 0))
    cap_info = {
        "width": int(size[0]) if len(size) > 0 else 0,
        "height": int(size[1]) if len(size) > 1 else 0,
    }
    manifest = {
        "format": "scope.golden",
        "version": 1,
        "case": args.case,
        "video": {
            "path": str(video.resolve()),
            "sha256": _sha256(video),
            "fps": round(float(fps), 4),
            "frames": int(total),
            "read_frames": int(read_frames),
            **cap_info,
        },
        "start_frame": start,
        "limit": int(limit),
        "stride": stride,
        "rows": rows,
        "station": str(station_obj.id),
        "station_name": str(getattr(station_obj, "name", "") or ""),
        "recipe": str(recipe_obj.id),
        "recipe_revision": int(getattr(recipe_obj, "revision", 0) or 0),
        "calibration": str(calib_obj.id),
        "config_sha256": {
            "station": _file_sha256(ROOT / "config" / "stations" / f"{args.station}.json"),
            "recipe": _file_sha256(ROOT / "config" / "recipes" / f"{args.recipe}.json"),
            "calibration": _file_sha256(ROOT / "config" / "calib" / f"{args.calib}.json"),
        },
        "env": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_s": round(elapsed, 2),
        "generator": "tools/golden_record.py",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(f"完成：{rows} 行 / {elapsed:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

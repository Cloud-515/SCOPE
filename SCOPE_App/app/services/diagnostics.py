"""诊断工具的原生实现。

``tools/`` 里的脚本是“写死路径的一次性分析”，而且 exe 不会带过去；诊断页
要能长期用，所以这里只保留可参数化的核心能力，界面把路径/区间传进来。
所有函数接收 ``JobContext``，支持进度与取消。
"""
from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from scope.config import ctor_kwargs
from scope.config.schema import recipe_from_dict
from scope.tracking import SceneTracker


def probe_video(path: str | Path) -> dict:
    path = str(path)
    if not path or not Path(path).exists():
        return {"ok": False, "error": "文件不存在"}
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"ok": False, "error": "无法打开（路径或编码不受支持）"}
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    return {"ok": True, "path": path, "width": width, "height": height,
            "fps": fps, "frames": frames,
            "duration": frames / fps if fps > 0 else 0.0}


def imwrite_unicode(path: str | Path, frame) -> bool:
    """中文路径下 cv2.imwrite 可能返回 True 却不落盘，统一走 imencode。"""
    if frame is None:
        return False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix or ".jpg", frame,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return False
    path.write_bytes(data.tobytes())
    return True


def export_keyframes(ctx, path: str, out_dir: str, count: int = 12) -> dict:
    info = probe_video(path)
    if not info.get("ok"):
        return info
    count = max(1, min(200, int(count)))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    saved: list[str] = []
    try:
        for i in range(count):
            if ctx.cancelled():
                break
            t = info["duration"] * i / max(count - 1, 1)
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok:
                continue
            target = out / f"t{t:07.2f}s.jpg"
            if imwrite_unicode(target, frame):
                saved.append(str(target))
            ctx.progress((i + 1) / count * 100.0, f"导出 {i + 1}/{count}")
    finally:
        cap.release()
    return {"ok": True, "info": info, "saved": saved, "out_dir": str(out)}


def grab_reference_frame(path: str, time_s: float = 0.0):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(time_s)) * 1000.0)
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def tracking_check(ctx, path: str, start_s: float, duration_s: float,
                   tracking: dict | None = None) -> dict:
    """跑一段跟踪，统计耗时/失锁/内点/缩放旋转，不改任何检测器。"""
    info = probe_video(path)
    if not info.get("ok"):
        return info
    fps = info["fps"] or 30.0
    tracking = dict(tracking or {})
    scale = float(tracking.pop("scale", 0.5))
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"ok": False, "error": "无法打开视频"}
    try:
        start_frame = max(0, int(float(start_s) * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ok, ref = cap.read()
        if not ok:
            return {"ok": False, "error": "起始帧读取失败"}
        tracker = SceneTracker(ref, scale=scale,
                               **ctor_kwargs(SceneTracker.__init__, tracking))
        frames = max(1, int(float(duration_s) * fps))
        times: list[float] = []
        inliers: list[int] = []
        lost = 0
        scales: list[float] = []
        angles: list[float] = []
        for i in range(frames):
            if ctx.cancelled():
                break
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            result = tracker.update(frame)
            times.append((time.perf_counter() - t0) * 1000.0)
            if result.ok:
                inliers.append(int(getattr(result, "inliers", 0)))
            else:
                lost += 1
            scales.append(float(getattr(result, "scale", 1.0)))
            angles.append(float(getattr(result, "angle_deg", 0.0)))
            if i % max(1, frames // 100) == 0:
                ctx.progress((i + 1) / frames * 100.0, f"跟踪 {i + 1}/{frames}")
    finally:
        cap.release()
    return {
        "ok": True,
        "info": info,
        "frames": len(times),
        "lost": lost,
        "lost_rate": lost / max(1, len(times)),
        "ms_mean": float(np.mean(times)) if times else 0.0,
        "ms_p95": float(np.percentile(times, 95)) if times else 0.0,
        "inliers_mean": float(np.mean(inliers)) if inliers else 0.0,
        "inliers_min": int(min(inliers)) if inliers else 0,
        "scale_range": [float(min(scales)), float(max(scales))] if scales else [],
        "angle_range": [float(min(angles)), float(max(angles))] if angles else [],
    }


def pipeline_bench(ctx, station, recipe, calib, start_s: float = 0.0,
                   duration_s: float = 10.0) -> dict:
    """按正式流水线跑一段，返回各环节耗时与工步结果（只读，不写配置）。"""
    from .engine import EnginePipeline

    try:
        pipe = EnginePipeline(station, recipe, calib)
    except BaseException as exc:                    # 文件缺失/相机打不开
        return {"ok": False, "error": str(exc)}
    try:
        fps = pipe.pipe.fps or 30.0
        if not pipe.is_live:
            pipe.seek(max(0, int(float(start_s) * fps)))
        total = max(1, int(float(duration_s) * fps))
        track_ms: list[float] = []
        detect_ms: list[float] = []
        render_ms: list[float] = []
        inliers: list[int] = []
        lost = 0
        last_state = None
        t_start = time.perf_counter()
        for i in range(total):
            if ctx.cancelled():
                break
            ok, frame = pipe.read()
            if not ok:
                break
            t = float(start_s) + i / fps
            t0 = time.perf_counter()
            track_res = pipe.track(frame)
            t1 = time.perf_counter()
            detected = pipe.detect(frame, t)
            t2 = time.perf_counter()
            try:
                pipe.render(frame, detected, 0.0, "")
            except Exception:
                pass
            t3 = time.perf_counter()
            track_ms.append((t1 - t0) * 1000.0)
            detect_ms.append((t2 - t1) * 1000.0)
            render_ms.append((t3 - t2) * 1000.0)
            inliers.append(int(getattr(track_res, "inliers", 0)))
            if not getattr(track_res, "ok", True):
                lost += 1
            last_state = detected.get("state")
            if i % max(1, total // 100) == 0:
                ctx.progress((i + 1) / total * 100.0, f"流水线 {i + 1}/{total}")
        elapsed = time.perf_counter() - t_start
    finally:
        try:
            pipe.pipe.cap.release()
        except Exception:
            pass
    steps = []
    if last_state is not None:
        for sid, stat in getattr(last_state, "steps", {}).items():
            steps.append({"id": sid, "name": stat.name, "status": stat.status,
                          "progress": float(stat.progress),
                          "detail": stat.detail})
    total_ms = np.sum(track_ms) + np.sum(detect_ms) + np.sum(render_ms) if track_ms else 0.0
    return {
        "ok": True,
        "frames": len(track_ms),
        "elapsed_s": elapsed,
        "fps": len(track_ms) / max(1e-6, elapsed),
        "track_ms": float(np.mean(track_ms)) if track_ms else 0.0,
        "detect_ms": float(np.mean(detect_ms)) if detect_ms else 0.0,
        "render_ms": float(np.mean(render_ms)) if render_ms else 0.0,
        "frame_ms": float(np.mean(np.array(track_ms) + np.array(detect_ms)
                                  + np.array(render_ms))) if track_ms else 0.0,
        "lost": lost,
        "lost_rate": lost / max(1, len(track_ms)),
        "inliers_mean": float(np.mean(inliers)) if inliers else 0.0,
        "inliers_min": int(min(inliers)) if inliers else 0,
        "steps": steps,
    }


class _SweepCtx:
    """把单次 pipeline_bench 的 0..100 进度映射到整组扫描。"""

    def __init__(self, parent, index: int, total: int, label: str) -> None:
        self.parent = parent
        self.index = index
        self.total = total
        self.label = label

    def progress(self, percent: float, message: str = "") -> None:
        overall = (self.index + max(0.0, min(100.0, percent)) / 100.0) / self.total
        self.parent.progress(overall * 100.0, f"{self.label} · {message}")

    def log(self, text: str) -> None:
        self.parent.log(text)

    def cancelled(self) -> bool:
        return self.parent.cancelled()


def sweep_param(ctx, station, recipe, calib, step_id: str, param: str,
                vmin: float, vmax: float, steps: int,
                start_s: float = 0.0, duration_s: float = 6.0) -> dict:
    """单参数离线扫描：每个值跑一小段正式流水线，返回目标工步末态进度。

    只读配方副本，不写配置；适合在“焊环阈值/吸尘阈值”这类连续参数上
    看拐点。扫描本身可能较慢，界面应使用短片段。
    """
    step = recipe.step_by_id(step_id)
    if step is None:
        return {"ok": False, "error": f"配方里没有工步 {step_id}"}
    n = max(2, min(20, int(steps)))
    values = [float(vmin) + (float(vmax) - float(vmin)) * i / (n - 1)
              for i in range(n)]
    results = []
    for i, value in enumerate(values):
        if ctx.cancelled():
            break
        try:
            copy = recipe_from_dict(asdict(recipe))
            target = copy.step_by_id(step_id)
            target.params[param] = value
            sub = _SweepCtx(ctx, i, n, f"{param}={value:g}")
            run = pipeline_bench(sub, station, copy, calib, start_s, duration_s)
        except Exception as exc:
            run = {"ok": False, "error": str(exc)}
        if not run.get("ok"):
            results.append({"value": value, "ok": False,
                            "error": run.get("error", "运行失败"),
                            "progress": 0.0, "status": ""})
            continue
        step_result = next((s for s in run.get("steps") or []
                            if str(s.get("id")) == str(step_id)), {})
        results.append({
            "value": value, "ok": True,
            "progress": float(step_result.get("progress") or 0.0),
            "status": str(step_result.get("status") or ""),
            "frames": run.get("frames", 0),
            "fps": run.get("fps", 0.0),
        })
        ctx.progress((i + 1) / n * 100.0, f"{param}={value:g} 完成")
    best = max((r for r in results if r.get("ok")),
               key=lambda r: r.get("progress", 0.0), default=None)
    return {"ok": True, "step_id": step_id, "param": param,
            "values": values, "results": results, "best": best}


def weld_probe(ctx, station, recipe, calib, end_s: float = 60.0,
               start_s: float = 0.0) -> dict:
    """跑一段正式流水线，返回焊环逐环末态与首次标记时间。

    为了得到真实基线/解锁过程，默认从 0 开始；``end_s`` 是分析截止的视频时间。
    这是诊断工具，结果只读，不写配方。
    """
    from .engine import EnginePipeline

    try:
        pipe = EnginePipeline(station, recipe, calib)
    except BaseException as exc:
        return {"ok": False, "error": str(exc)}
    p = pipe.pipe
    cap = p.cap
    fps = p.fps or 30.0
    weld = p.weld
    names = [s.name for s in weld.states]
    first = [0.0] * len(names)
    premature = 0
    frames = 0
    try:
        if not pipe.is_live:
            # 构造时停在参考帧，必须显式回到起始帧；否则从 26.4s 才开始。
            pipe.seek(int(start_s * fps))
        idx = int(start_s * fps)
        end_frame = int(end_s * fps)
        while idx <= end_frame:
            if ctx.cancelled():
                break
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            pipe.track(frame)
            pipe.detect(frame, t)
            for i, st in enumerate(weld.states):
                if st.marked and not first[i]:
                    first[i] = float(st.marked_at or t)
                    if st.contact or weld._state[i] == "contact":
                        premature += 1
            frames += 1
            idx += 1
            if frames % max(1, int((end_frame - int(start_s * fps)) / 100)) == 0:
                ctx.progress(min(99.0, (idx - start_s * fps)
                                 / max(1, end_frame - start_s * fps) * 100),
                             f"分析 {t:.1f}s")
    finally:
        try:
            cap.release()
        except Exception:
            pass
    rings = []
    for i, st in enumerate(weld.states):
        info = weld._base[i] or {}
        rings.append({
            "name": st.name, "row": st.row, "col": st.col,
            "marked": bool(st.marked), "marked_at": round(first[i], 3),
            "state": st.state, "line_ratio": round(float(st.line_ratio), 4),
            "dark_ratio": round(float(st.dark_ratio), 4),
            "contact": bool(st.contact), "glare": round(float(st.glare), 4),
            "base_frames": int(info.get("base_frames", 0) or 0),
            "pad_ratio": round(float(info.get("pad_ratio", 0.0) or 0.0), 3),
            "baseline_ok": bool(info) and int(info.get("base_frames", 0) or 0) >= 8
                           and float(info.get("pad_ratio", 0.0) or 0.0) >= 0.05,
        })
    return {"ok": True, "frames": frames, "end_s": end_s,
            "marked": sum(1 for r in rings if r["marked"]),
            "total": len(rings), "waiting_ring": weld.waiting_ring,
            "premature_contact": premature,
            "backfill": weld.backfill_names, "rings": rings}


def export_diagnostics_zip(ctx, payload: dict, keyframe_dir: str,
                           path: str) -> dict:
    """把本次会话的诊断结果全量打包为 zip（文本/CSV/PNG/关键帧）。"""
    import csv
    import io
    import json
    import zipfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        def write_text(name: str, text: str) -> None:
            nonlocal count
            zf.writestr(name, str(text or ""))
            count += 1

        for name, text in (payload.get("texts") or {}).items():
            write_text(f"results/{name}.txt", text)
        meta = payload.get("meta") or {}
        write_text("meta.json", json.dumps(meta, ensure_ascii=False, indent=2))
        signals = payload.get("signals") or {}
        columns = signals.get("columns") or []
        rows = signals.get("rows") or []
        if columns and rows:
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            zf.writestr("results/signals.csv", "\ufeff" + buf.getvalue())
            count += 1
        weld = payload.get("weld") or {}
        if weld.get("headers") and weld.get("rows"):
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(weld["headers"])
            writer.writerows(weld["rows"])
            zf.writestr("results/weld_rings.csv", "\ufeff" + buf.getvalue())
            count += 1
        frame = payload.get("frame")
        if frame is not None:
            try:
                from PIL import Image
                rgb = frame[:, :, ::-1]
                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf, format="PNG")
                zf.writestr("results/last_frame.png", buf.getvalue())
                count += 1
            except Exception:
                pass
        if ctx.cancelled():
            return {"ok": False, "error": "已取消"}
        folder = Path(keyframe_dir) if keyframe_dir else None
        if folder is not None and folder.is_dir():
            files = [p for p in sorted(folder.rglob("*")) if p.is_file()]
            for index, src in enumerate(files):
                if ctx.cancelled():
                    return {"ok": False, "error": "已取消"}
                rel = src.relative_to(folder)
                zf.write(src, f"keyframes/{rel.as_posix()}")
                count += 1
                if files:
                    ctx.progress(60 + 35 * (index + 1) / len(files),
                                 f"打包关键帧 {index + 1}/{len(files)}")
    return {"ok": True, "path": str(path), "files": count}
 

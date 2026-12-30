"""逐件录像旁路：检测线程只投帧，独立线程编码写盘。

设计要点
--------
* ``submit()`` 永不阻塞检测线程；队列满就丢帧并计数。
* PyAV/libx264 优先（支持按 PTS 写 VFR），没有时回退 OpenCV；
  编码失败只影响录像，不影响检测。
* 视频先写系统临时目录（ASCII 路径），收尾时移动到记录目录，
  规避 OpenCV/FFmpeg 在中文输出路径上的兼容问题。
* 记录目录里放一个 ``<id>.mp4.part`` 空标记，追溯页据此显示“录制中”。
* 收尾写 ``<id>.video.json`` 旁车文件，记录视频状态、帧数、大小、
  实际起止时间；追溯页优先读它。
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

try:                                            # 可选依赖，和音频门控一致
    import av
except Exception:                               # pragma: no cover
    av = None

_HAS_X264 = bool(av is not None and "libx264" in getattr(av, "codecs_available", ()))
_HW_FAILED: set[str] = set()          # 运行中编码失败过的硬件编码器，下次不再尝试
_HW_OK: dict[str, bool] = {}          # 一次性硬件探测结果


def _codec_options(codec: str, cfg: "ClipConfig") -> dict:
    if codec == "h264_nvenc":
        return {"preset": "p4", "tune": "hq",
                "rc": "vbr", "cq": str(int(cfg.crf))}
    if codec == "h264_qsv":
        return {"preset": "fast"}
    return {"crf": str(int(cfg.crf)), "preset": str(cfg.preset),
            "threads": str(int(cfg.threads))}


def _probe_hw(codec: str, cfg: "ClipConfig") -> bool:
    """一次性探测硬件编码器；避免工业机没有 GPU 时第一段录像必失败。"""
    if codec in _HW_OK:
        return _HW_OK[codec]
    ok = False
    tmp = ""
    container = None
    try:
        fd, tmp = tempfile.mkstemp(prefix="scope_hw_probe_", suffix=".mp4")
        os.close(fd)
        container = av.open(tmp, "w", format="mp4")
        stream = container.add_stream(codec, rate=15)
        stream.width, stream.height = 320, 240
        stream.pix_fmt = "yuv420p"
        stream.options = _codec_options(codec, cfg)
        frame = av.VideoFrame.from_ndarray(
            np.zeros((240, 320, 3), np.uint8), format="bgr24")
        frame.pts = 0
        frame.time_base = Fraction(1, 15)
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        ok = True
    except Exception:
        ok = False
    finally:
        try:
            if container is not None:
                container.close()
        except Exception:
            pass
        _remove(Path(tmp) if tmp else None)
    _HW_OK[codec] = ok
    return ok


def _even(value: int) -> int:
    value = int(value)
    return max(2, value - value % 2)


def _write_json(path: Path, data: dict) -> None:
    """旁车/状态文件原子写（不依赖配置层，避免循环导入）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def _move_file(src: str | Path, dst: str | Path) -> None:
    """跨盘/中文路径都能用的移动：优先 os.replace，失败退回 shutil.move。"""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dst.exists():
            dst.unlink()
        os.replace(src, dst)
        return
    except OSError:
        pass
    if dst.exists():
        try:
            dst.unlink()
        except OSError:
            pass
    shutil.move(str(src), str(dst))


def _remove(path: Path) -> None:
    try:
        if path and Path(path).exists():
            Path(path).unlink()
    except OSError:
        pass


@dataclass
class ClipConfig:
    """逐件录像参数（全部来自 app.json output.clip）。"""
    enabled: bool = True
    policy: str = "all"             # all | ng | sample
    sample_every: int = 10
    scale: float = 0.667
    fps: float = 15.0
    codec: str = "auto"             # auto | h264 | mp4v
    crf: int = 26
    preset: str = "veryfast"
    threads: int = 2
    post_roll_s: float = 3.0
    max_clip_s: float = 600.0
    max_clip_mb: float = 500.0
    queue_size: int = 12
    view: str = "canvas"            # canvas | raw
    min_free_gb: float = 2.0        # 录像目录剩余空间低于此值停止录像

    @classmethod
    def from_dict(cls, data: dict | None) -> "ClipConfig":
        raw = dict(data or {})

        def _float(key: str, default: float, lo: float, hi: float) -> float:
            try:
                value = float(raw.get(key, default))
            except (TypeError, ValueError):
                value = default
            return max(lo, min(hi, value))

        def _int(key: str, default: int, lo: int, hi: int) -> int:
            try:
                value = int(raw.get(key, default))
            except (TypeError, ValueError):
                value = default
            return max(lo, min(hi, value))

        policy = str(raw.get("policy", "all") or "all").lower()
        if policy not in ("all", "ng", "sample"):
            policy = "all"
        codec = str(raw.get("codec", "auto") or "auto").lower()
        if codec not in ("auto", "h264", "libx264", "mp4v"):
            codec = "auto"
        view = str(raw.get("view", "canvas") or "canvas").lower()
        if view not in ("canvas", "raw"):
            view = "canvas"
        return cls(
            enabled=bool(raw.get("enabled", True)),
            policy=policy,
            sample_every=_int("sample_every", 10, 1, 10000),
            scale=_float("scale", 0.667, 0.1, 1.0),
            fps=_float("fps", 15.0, 1.0, 60.0),
            codec=codec,
            crf=_int("crf", 26, 0, 51),
            preset=str(raw.get("preset", "veryfast") or "veryfast"),
            threads=_int("threads", 2, 1, 16),
            post_roll_s=_float("post_roll_s", 3.0, 0.0, 60.0),
            max_clip_s=_float("max_clip_s", 600.0, 10.0, 7200.0),
            max_clip_mb=_float("max_clip_mb", 500.0, 16.0, 20000.0),
            queue_size=_int("queue_size", 12, 2, 120),
            view=view,
            min_free_gb=_float("min_free_gb", 2.0, 0.0, 10000.0),
        )


class _ClipWriter:
    """单个文件的编码器；只在写盘线程里使用。"""

    def __init__(self, path: str | Path, cfg: ClipConfig, fps: float,
                 size: tuple[int, int] | None, token: str) -> None:
        self.final = Path(path)
        self.cfg = cfg
        self.token = token
        self.fps = max(1.0, min(float(fps or cfg.fps), float(cfg.fps)))
        self.src_size = size or (0, 0)
        self.width = self.height = 0
        self.frames = 0
        self.bytes = 0
        self.start_t = 0.0
        self.end_t = 0.0
        self.last_write_t: float | None = None
        self.last_pts = -1
        self.encode_s = 0.0
        self.truncated = False
        self.closed = False
        self.encoder = ""
        self.tmp = ""
        self.marker = Path(str(self.final) + ".part")
        self._av = None
        self._stream = None
        self._cv = None

    # ------------------------------------------------------------ 打开
    def _target_size(self, frame) -> tuple[int, int]:
        h, w = frame.shape[:2]
        if self.src_size and self.src_size[0] > 1 and self.src_size[1] > 1:
            w, h = int(self.src_size[0]), int(self.src_size[1])
        scale = self.cfg.scale
        if scale < 0.999:
            w = int(round(w * scale))
            h = int(round(h * scale))
        return _even(w), _even(h)

    def open(self) -> None:
        self.final.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix="scope_clip_", suffix=".mp4")
        os.close(fd)
        self.tmp = tmp
        try:
            self.marker.write_text("recording", encoding="utf-8")
        except OSError:
            pass

    def _open_encoder(self, frame) -> None:
        w, h = self._target_size(frame)
        self.width, self.height = w, h
        codec = self.cfg.codec
        if codec in ("auto", "h264", "libx264") and av is not None:
            try:
                self._open_pyav(w, h)
                return
            except Exception:
                self._close_pyav()
                if codec == "h264":
                    # 明确要求 H.264 时再试一次 OpenCV 的 avc1，否则直接回退 mp4v
                    if self._open_cv(w, h, "avc1"):
                        return
        if codec != "mp4v" and self._open_cv(w, h, "avc1"):
            return
        if not self._open_cv(w, h, "mp4v"):
            raise RuntimeError("无法创建 mp4 编码器（PyAV/OpenCV 均失败）")

    def _open_pyav(self, w: int, h: int) -> None:
        """优先硬件编码（NVENC/QSV），失败再回退 libx264。

        硬件编码把主要算力放到 GPU，检测线程的 CPU 占用几乎不变；
        工业机没有对应硬件时自动回退 CPU 编码。
        """
        available = set(getattr(av, "codecs_available", ()))
        candidates: list[str] = []
        if self.cfg.codec in ("auto", "h264"):
            for codec in ("h264_nvenc", "h264_qsv"):
                if (codec in available and codec not in _HW_FAILED
                        and _probe_hw(codec, self.cfg)):
                    candidates.append(codec)
        if _HAS_X264:
            candidates.append("libx264")
        last_error: Exception | None = None
        for codec in candidates:
            container = None
            try:
                container = av.open(self.tmp, "w", format="mp4")
                stream = container.add_stream(
                    codec, rate=max(1, int(round(self.fps))))
                stream.width, stream.height = w, h
                stream.pix_fmt = "yuv420p"
                stream.options = _codec_options(codec, self.cfg)
                # 变帧率毫秒 PTS：编码器 time_base 必须同步为 1/1000；默认
                # 1/fps 粒度太粗，PTS 舍入重复会让 MP4 mux 报 EINVAL(22)。
                stream.codec_context.time_base = Fraction(1, 1000)
                self._av = container
                self._stream = stream
                self.encoder = f"pyav/{codec}"
                return
            except Exception as exc:
                last_error = exc
                try:
                    if container is not None:
                        container.close()
                except Exception:
                    pass
        raise RuntimeError(f"PyAV 编码器不可用：{last_error}")

    def _open_cv(self, w: int, h: int, fourcc: str) -> bool:
        writer = cv2.VideoWriter(
            self.tmp, cv2.VideoWriter_fourcc(*fourcc), self.fps, (w, h))
        if not writer.isOpened():
            try:
                writer.release()
            except Exception:
                pass
            return False
        self._cv = writer
        self.encoder = f"opencv/{fourcc}"
        return True

    # ------------------------------------------------------------ 写帧
    def write(self, frame, t: float) -> None:
        if self.closed or frame is None or getattr(frame, "size", 0) == 0:
            return
        # 逐件录像按目标帧率抽样（默认 15fps）：检测仍可跑到 25~30fps，
        # 编码量按目标帧率封顶，PTS 仍用真实时间，回放不会变速。
        if self.last_write_t is not None:
            interval = 1.0 / max(1.0, self.fps)
            if float(t) - self.last_write_t < interval * 0.9:
                return
        if self._av is None and self._cv is None:
            self._open_encoder(frame)
        if self.frames == 0:
            self.start_t = float(t)
        self.end_t = float(t)
        self.last_write_t = float(t)
        w, h = self.width, self.height
        if (frame.shape[1], frame.shape[0]) != (w, h):
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        frame = np.ascontiguousarray(frame)
        enc_t = time.perf_counter()
        if self._av is not None:
            pts = int(round((float(t) - self.start_t) * 1000.0))
            if pts <= self.last_pts:
                pts = self.last_pts + 1
            self.last_pts = pts
            vf = av.VideoFrame.from_ndarray(frame, format="bgr24")
            vf.pts = pts
            vf.time_base = Fraction(1, 1000)
            for packet in self._stream.encode(vf):
                self._av.mux(packet)
        else:
            self._cv.write(frame)
        self.encode_s += time.perf_counter() - enc_t
        self.frames += 1
        if self.frames % 30 == 0:
            try:
                self.bytes = os.path.getsize(self.tmp)
            except OSError:
                pass
            if self.end_t - self.start_t > self.cfg.max_clip_s:
                self.truncated = True
            if self.bytes > self.cfg.max_clip_mb * 1e6:
                self.truncated = True

    # ------------------------------------------------------------ 收尾
    def _close_pyav(self) -> None:
        container, stream = self._av, self._stream
        self._av = self._stream = None
        if container is None:
            return
        try:
            if stream is not None:
                for packet in stream.encode():
                    container.mux(packet)
        finally:
            try:
                container.close()
            except Exception:
                pass

    def _close_cv(self) -> None:
        writer, self._cv = self._cv, None
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass

    def close(self, keep: bool = True) -> dict:
        if self.closed:
            return {"status": "closed", "frames": self.frames, "path": str(self.final)}
        self.closed = True
        try:
            self._close_pyav()
            self._close_cv()
        except Exception:
            pass
        try:
            self.bytes = os.path.getsize(self.tmp) if self.tmp and os.path.exists(self.tmp) else 0
        except OSError:
            self.bytes = 0
        status = "saved"
        error = ""
        if keep and self.frames > 0 and self.bytes > 0:
            try:
                _move_file(self.tmp, self.final)
                self.tmp = ""
            except Exception as exc:                # 移动失败也算录像失败
                status, error = "failed", f"移动文件失败：{exc}"
        elif not keep:
            status = "discarded"
        else:
            status = "failed"
            error = "没有写入任何视频帧"
        if status != "saved":
            _remove(Path(self.tmp) if self.tmp else None)
        if status == "failed":
            _remove(self.final)
        _remove(self.marker)
        meta = {
            "status": status,
            "token": self.token,
            "file": self.final.name,
            "path": str(self.final),
            "frames": int(self.frames),
            "bytes": int(self.bytes),
            "start_s": round(float(self.start_t), 3),
            "end_s": round(float(self.end_t), 3),
            "duration_s": round(max(0.0, self.end_t - self.start_t), 3),
            "width": int(self.width),
            "height": int(self.height),
            "fps": round(float(self.fps), 3),
            "encoder": self.encoder,
            "encode_s": round(float(self.encode_s), 3),
            "encode_ms_per_frame": round(
                self.encode_s / max(1, self.frames) * 1000.0, 2),
            "truncated": bool(self.truncated),
            "error": error,
        }
        if status in ("saved", "failed") and (self.frames > 0 or error):
            try:
                _write_json(self.final.with_suffix(".video.json"), meta)
            except OSError:
                pass
        return meta


class ClipRecorder:
    """逐件录像接收器：一个写盘线程 + 有界队列。"""

    def __init__(self, cfg: ClipConfig, on_event=None) -> None:
        self.cfg = cfg
        self.on_event = on_event
        self.dropped = 0
        self._q: queue.Queue = queue.Queue(maxsize=max(2, int(cfg.queue_size)))
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="scope-clip-writer", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ 外部接口
    def open(self, token: str, path: str | Path, t0: float, fps: float,
             size: tuple[int, int] | None = None) -> None:
        self._control(("open", token, str(path), float(t0),
                       float(fps or self.cfg.fps), tuple(size or (0, 0))))

    def submit(self, token: str, frame, t: float) -> None:
        if self._stop.is_set() or frame is None:
            return
        try:
            self._q.put_nowait(("frame", token, frame, float(t)))
        except queue.Full:
            self.dropped += 1

    def close(self, token: str, keep: bool = True) -> None:
        self._control(("close", token, bool(keep)))

    def shutdown(self, wait: float = 5.0) -> None:
        self._stop.set()
        self._control(("shutdown",), force=True)
        if self._thread.is_alive():
            self._thread.join(timeout=max(0.1, float(wait)))

    def queue_size(self) -> int:
        try:
            return self._q.qsize()
        except NotImplementedError:
            return 0

    # ------------------------------------------------------------ 内部
    def _control(self, cmd: tuple, force: bool = False) -> None:
        """控制命令不能被丢帧挤掉：队列满时先丢一帧再入队。"""
        for _ in range(4):
            try:
                self._q.put_nowait(cmd)
                return
            except queue.Full:
                try:
                    self._q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
        if force:
            try:
                self._q.put(cmd, timeout=1.0)
            except queue.Full:
                pass

    def _emit(self, event: dict) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event)
        except Exception:
            pass

    def _run(self) -> None:
        # 编码线程让出 CPU 优先级：宁可录像丢帧，也不和检测线程抢算力。
        if os.name == "nt":
            try:
                import ctypes
                k32 = ctypes.windll.kernel32
                k32.SetThreadPriority(k32.GetCurrentThread(), -1)  # BELOW_NORMAL
            except Exception:
                pass
        writer: _ClipWriter | None = None
        active_token = ""
        while True:
            try:
                cmd = self._q.get(timeout=0.2)
            except queue.Empty:
                if self._stop.is_set():
                    break
                continue
            kind = cmd[0]
            if kind == "open":
                _, token, path, _t0, fps, size = cmd
                if writer is not None:
                    meta = writer.close(keep=True)
                    self._emit(meta)
                writer = _ClipWriter(path, self.cfg, fps, size, token)
                active_token = token
                try:
                    writer.open()
                except Exception as exc:
                    self._emit({"status": "failed", "token": token,
                                "path": path, "error": f"创建录像文件失败：{exc}",
                                "frames": 0, "bytes": 0})
                    writer = None
                    active_token = ""
            elif kind == "frame":
                _, token, frame, t = cmd
                if writer is None or token != active_token:
                    continue
                try:
                    writer.write(frame, t)
                    if writer.truncated:
                        meta = writer.close(keep=True)
                        meta["status"] = "truncated"
                        self._emit(meta)
                        writer = None
                        active_token = ""
                except Exception as exc:
                    if writer is not None and "nvenc" in (writer.encoder or ""):
                        _HW_FAILED.add("h264_nvenc")
                    elif writer is not None and "qsv" in (writer.encoder or ""):
                        _HW_FAILED.add("h264_qsv")
                    meta = writer.close(keep=False) if writer else {}
                    meta.update({"status": "failed", "token": token,
                                 "error": f"编码失败：{exc}"})
                    self._emit(meta)
                    writer = None
                    active_token = ""
            elif kind == "close":
                _, token, keep = cmd
                if writer is not None and token == active_token:
                    meta = writer.close(keep=keep)
                    self._emit(meta)
                    writer = None
                    active_token = ""
            elif kind == "shutdown":
                if writer is not None:
                    meta = writer.close(keep=True)
                    self._emit(meta)
                    writer = None
                break
        if writer is not None:
            meta = writer.close(keep=True)
            self._emit(meta)


def self_check(cfg: ClipConfig | None = None,
               records_root: str | Path | None = None) -> dict:
    """现场自检：编码器、写盘、磁盘空间。QtMultimedia 由 App 层补充。"""
    cfg = cfg or ClipConfig()
    result = {
        "ok": False, "pyav": av is not None, "libx264": bool(_HAS_X264),
        "nvenc": False, "qsv": False, "opencv_mp4v": False,
        "chosen": "", "write_ok": False, "free_gb": 0.0, "disk_gb": 0.0,
        "errors": [],
    }
    if av is not None:
        available = set(getattr(av, "codecs_available", ()))
        if "h264_nvenc" in available:
            result["nvenc"] = bool(_probe_hw("h264_nvenc", cfg))
        if "h264_qsv" in available:
            result["qsv"] = bool(_probe_hw("h264_qsv", cfg))
    # OpenCV mp4v 回退
    try:
        fd, tmp = tempfile.mkstemp(prefix="scope_cv_probe_", suffix=".mp4")
        os.close(fd)
        writer = cv2.VideoWriter(
            tmp, cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 64))
        result["opencv_mp4v"] = bool(writer.isOpened())
        try:
            writer.release()
        except Exception:
            pass
        _remove(Path(tmp))
    except Exception:
        result["opencv_mp4v"] = False
    codec = str(cfg.codec or "auto").lower()
    if codec == "mp4v":
        result["chosen"] = "opencv/mp4v" if result["opencv_mp4v"] else ""
    elif codec == "libx264":
        result["chosen"] = "pyav/libx264" if result["libx264"] else ""
    else:
        for name, key in (("h264_nvenc", "nvenc"), ("h264_qsv", "qsv"),
                          ("libx264", "libx264")):
            if result[key]:
                result["chosen"] = f"pyav/{name}"
                break
    if not result["chosen"] and result["opencv_mp4v"]:
        result["chosen"] = "opencv/mp4v"
    if records_root is not None:
        root = Path(records_root)
        try:
            root.mkdir(parents=True, exist_ok=True)
            probe = root / ".scope_write_test"
            probe.write_bytes(b"scope")
            probe.unlink()
            result["write_ok"] = True
        except OSError as exc:
            result["errors"].append(f"录像目录不可写：{exc}")
        try:
            usage = shutil.disk_usage(str(root))
            result["free_gb"] = usage.free / 1e9
            result["disk_gb"] = usage.total / 1e9
        except OSError:
            pass
    if not result["chosen"]:
        result["errors"].append("没有可用的 H.264/mp4v 编码器")
    if records_root is not None and not result["write_ok"]:
        result["errors"].append("录像目录写入测试失败")
    result["ok"] = bool(result["chosen"] and result["write_ok"]
                        and not result["errors"])
    return result


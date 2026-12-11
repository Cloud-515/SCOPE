"""检测记录：一轮工件 -> 一条索引 + 一份详情 + 一份信号 CSV。

为什么用 JSONL 索引而不是数据库
--------------------------------
记录量在 Demo/单工位场景是“每件一条”，几千到几万条扫描完全够用；JSONL
可以直接打开看、坏行只丢一行、导出简单，也不给打包增加依赖。页面对外只
依赖 ``RecordStore``，将来真要换 SQLite 时不用动界面。

目录::

    data/records/index.jsonl
    data/records/YYYYMMDD/<id>.json
    data/records/YYYYMMDD/<id>.csv
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import statistics
import tempfile
import threading
import time
import uuid
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from PySide6.QtCore import QObject, Signal

from .events import EventBus

SUMMARY_FIELDS = (
    "id", "created_at", "started_at", "ended_at", "station_id", "station_name",
    "recipe_id", "recipe_name", "recipe_version", "recipe_revision",
    "calibration_id", "source", "source_time_start", "source_time_end",
    "result", "required_done", "required_total", "steps_done", "steps_total",
    "cycle_time_s", "operator", "operator_id", "shift", "shift_id", "detail",
    "note", "signals_file", "alarms_count", "manual_count", "manual_by",
    "manual_by_ids", "manual_shifts", "manual_reasons", "manual_reason_codes",
    "flow_real", "video_file", "video_start_s", "video_end_s", "videos",
)

RESULT_LABELS = {"ok": "OK", "ng": "NG", "partial": "中断",
                 "incomplete": "未完成", "idle": "试跑"}

_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_CAMERA_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {
    f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
# 导入包上限：正常单件数据包是百 MB 级，这里只挡明显的 ZIP bomb
_MAX_BUNDLE_BYTES = 16 * 1024 ** 3
_MAX_MEMBER_BYTES = 8 * 1024 ** 3
_MAX_TEXT_BYTES = 64 * 1024 ** 2


def _safe_record_id(value) -> str:
    text = str(value or "").strip()
    if not text or text.split(".", 1)[0].upper() in _RESERVED_NAMES:
        return ""
    return text if _RECORD_ID_RE.match(text) else ""


def _safe_camera_id(value) -> str:
    text = str(value or "").strip()
    if not text or text.upper() in _RESERVED_NAMES:
        return ""
    return text if _CAMERA_ID_RE.match(text) else ""


def result_label(value: str) -> str:
    return RESULT_LABELS.get(str(value or "").lower(), str(value or "—"))


def effective_result(row: dict | None) -> str:
    """展示/统计用的结果：把“没有任何工步结论的中断”视为试跑。

    新记录由引擎直接写 result="idle"；旧记录没有这个类型，只能按
    ``steps_done == 0``（没有任何 OK 工步）近似。只影响界面、统计与导出，
    不改写磁盘上的原始记录（详情 JSON 仍是当时的真实结果）。
    """
    data = row or {}
    result = str(data.get("result") or "").lower()
    # 流向分件“产品确实到位过”是真件结论，不能因为 steps_done=0 被当成试跑
    flow_real = bool(data.get("flow_real")) or str(
        data.get("detail") or "") == "flow_exit"
    if result in ("partial", "incomplete") and not flow_real:
        done = data.get("steps_done")
        if done not in (None, ""):
            try:
                if int(done) <= 0:
                    return "idle"
            except (TypeError, ValueError):
                pass
    return result


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _coerce(value):
    """CSV 里能变成数字的就变成数字，方便图表直接用。"""
    text = str(value)
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return value


class RecordStore(QObject):
    """记录的唯一读写入口。"""

    recordAdded = Signal(dict)

    def __init__(self, root: str | Path | None = None, parent=None) -> None:
        super().__init__(parent)
        if root is None:
            try:
                from scope.runtime import workspace_root
                root = workspace_root() / "data" / "records"
            except Exception:
                root = Path("data") / "records"
        self.root = Path(root)
        self.index_path = self.root / "index.jsonl"
        self._entries: list[dict] = []
        self._index_sig: tuple[int, int] | None = None
        self._index_lock = threading.RLock()
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    # ------------------------------------------------------------ 索引
    @staticmethod
    def _signature(path: Path) -> tuple[int, int] | None:
        try:
            st = path.stat()
            return (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return None

    def _load_index(self, force: bool = False) -> list[dict]:
        with self._index_lock:
            return self._load_index_locked(force)

    def _load_index_locked(self, force: bool = False) -> list[dict]:
        sig = self._signature(self.index_path)
        if not force and sig is not None and sig == self._index_sig:
            return self._entries
        entries: dict[str, dict] = {}
        if self.index_path.exists():
            try:
                with open(self.index_path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        rid = str(row.get("id") or "")
                        if rid:
                            entries[rid] = row
            except OSError:
                pass
        if not entries:
            entries = self._scan_details()
        self._entries = list(entries.values())
        self._index_sig = self._signature(self.index_path)
        return self._entries

    def _scan_details(self) -> dict[str, dict]:
        """索引丢了/损坏时，从详情文件重建，避免整页空白。"""
        out: dict[str, dict] = {}
        try:
            paths = list(self.root.glob("*/*.json"))
        except OSError:
            return out
        for path in paths:
            if path.name.endswith(".video.json"):
                continue
            if path.parent.name.startswith("."):
                continue
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, json.JSONDecodeError):
                continue
            entry = self._entry(data, path)
            if entry.get("id"):
                out[str(entry["id"])] = entry
        return out

    def _entry(self, summary: dict, detail_path: Path | None = None) -> dict:
        entry = {key: summary.get(key, "") for key in SUMMARY_FIELDS}
        if detail_path is not None:
            try:
                entry["detail"] = str(detail_path.relative_to(self.root)).replace("\\", "/")
            except ValueError:
                entry["detail"] = str(detail_path)
        return entry

    def append(self, summary: dict, signals: list[dict] | None = None) -> dict:
        """写入一轮记录，返回索引项。失败抛 OSError，由调用方记事件。"""
        data = dict(summary)
        created = str(data.get("created_at") or _now_iso())
        data["created_at"] = created
        data.setdefault("started_at", created)
        data.setdefault("ended_at", _now_iso())
        data.setdefault("result", "incomplete")
        data.setdefault("required_done", 0)
        data.setdefault("required_total", 0)
        data.setdefault("steps_done", 0)
        data.setdefault("steps_total", 0)
        data.setdefault("cycle_time_s", 0.0)
        data.setdefault("alarms_count", len(data.get("alarms") or []))
        note = str(data.pop("detail", "") or "")
        if note:
            data["note"] = note
        station = str(data.get("station_id") or "ST")
        stamp = created[:10].replace("-", "") or datetime.now().strftime("%Y%m%d")
        rid = str(data.get("id") or "")
        if not rid:
            rid = f"{datetime.now():%Y%m%d-%H%M%S}-{station}-{uuid.uuid4().hex[:4]}"
        data["id"] = rid
        folder = self.root / stamp
        folder.mkdir(parents=True, exist_ok=True)
        detail_rel = f"{stamp}/{rid}.json"
        signals_rel = f"{stamp}/{rid}.csv"
        rows = list(signals or [])
        data["signals_file"] = signals_rel if rows else ""
        data["alarms_count"] = len(data.get("alarms") or [])
        data.pop("signals", None)

        # 先写详情和信号，最后追加索引：中途崩溃只会留下孤立文件，
        # 不会出现“索引有记录但详情打不开”。
        self._atomic_json(folder / f"{rid}.json", data)
        if rows:
            self._atomic_csv(folder / f"{rid}.csv", rows)
        else:
            try:
                (folder / f"{rid}.csv").unlink()
            except OSError:
                pass
        entry = self._entry(data)
        entry["detail"] = detail_rel
        entry["signals_file"] = signals_rel
        self._append_index(entry)
        self._load_index(force=True)
        self.recordAdded.emit(entry)
        return entry

    def _append_index(self, entry: dict) -> None:
        with self._index_lock:
            self._append_index_locked(entry)

    def _append_index_locked(self, entry: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if self.index_path.exists() and self.index_path.stat().st_size > 0:
            try:
                with open(self.index_path, "rb") as fh:
                    fh.seek(-1, 2)
                    if fh.read(1) != b"\n":
                        with open(self.index_path, "a", encoding="utf-8") as out:
                            out.write("\n")
            except OSError:
                pass
        with open(self.index_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @staticmethod
    def _atomic_json(path: Path, data: dict) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        tmp.replace(path)

    @staticmethod
    def _atomic_csv(path: Path, rows: list[dict]) -> None:
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in keys})
        tmp.replace(path)

    # ------------------------------------------------------------ 完整性
    def reindex(self) -> int:
        """从详情文件重建 index.jsonl。

        导入、覆盖或索引损坏后都走这里；详情文件才是唯一事实来源。
        """
        with self._index_lock:
            return self._reindex_locked()

    def _reindex_locked(self) -> int:
        entries: dict[str, dict] = {}
        for path in self.root.glob("*/*.json"):
            if path.name.endswith(".video.json"):
                continue
            if path.parent.name.startswith("."):
                continue
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, json.JSONDecodeError):
                continue
            entry = self._entry(data, path)
            rid = str(entry.get("id") or "")
            if rid:
                entries[rid] = entry
        ordered = sorted(entries.values(),
                         key=lambda r: str(r.get("created_at") or ""), reverse=True)
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_name(self.index_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            for row in ordered:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, self.index_path)
        self._entries = ordered
        self._index_sig = self._signature(self.index_path)
        return len(ordered)

    def ensure_index(self) -> bool:
        """有详情但索引缺失/不完整（导入中断/崩溃）时自动重建。"""
        with self._index_lock:
            try:
                if not self.index_path.exists():
                    self.reindex()
                    return True
                index_ids = self._index_ids()
                # 只数详情文件，不解析 JSON：既能发现空/少行索引，又不拖慢启动
                if not index_ids or len(index_ids) != len(self._detail_paths()):
                    self.reindex()
                    return True
                for row in self._load_index():
                    rel = str(row.get("detail") or "")
                    if not rel:
                        continue
                    path = self._safe_path(rel)
                    if path is None or not path.is_file():
                        self.reindex()
                        return True
                return False
            except OSError:
                return False

    def _detail_paths(self) -> list[Path]:
        out: list[Path] = []
        for path in self.root.glob("*/*.json"):
            if path.name.endswith(".video.json"):
                continue
            if path.parent.name.startswith("."):
                continue
            out.append(path)
        return out

    def _index_ids(self) -> set[str]:
        ids: set[str] = set()
        try:
            with open(self.index_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rid = str(row.get("id") or "")
                    if rid:
                        ids.add(rid)
        except OSError:
            pass
        return ids

    def _inside(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.root.resolve())
            return True
        except (OSError, ValueError):
            return False

    def _safe_path(self, rel: str | Path | None) -> Path | None:
        """只接受记录根目录内的相对路径；拒绝绝对路径、盘符和 ..。"""
        text = str(rel or "").strip()
        if not text:
            return None
        p = Path(text)
        if p.is_absolute() or p.drive or p.root or ".." in p.parts:
            return None
        full = self.root / p
        return full if self._inside(full) else None

    def detail_path(self, record_id: str) -> Path | None:
        rid = str(record_id or "")
        if not rid:
            return None
        if len(rid) >= 8 and rid[:8].isdigit():
            direct = self._safe_path(Path(rid[:8]) / f"{rid}.json")
            if direct is not None and direct.is_file():
                return direct
        for row in self._load_index():
            if str(row.get("id")) == rid:
                candidate = self._safe_path(row.get("detail"))
                if candidate is not None and candidate.is_file():
                    return candidate
        return None

    def _thumbs_dir(self, record_id: str) -> Path | None:
        """一条记录的确认帧目录：<日期>/<记录ID>.thumbs。"""
        detail = self.detail_path(record_id)
        if detail is None:
            return None
        return Path(str(detail.with_suffix("")) + ".thumbs")

    def record_files(self, record_id: str) -> dict:
        """返回一条记录的详情、信号、录像、录像旁车路径。"""
        rid = str(record_id or "")
        detail = self.detail_path(rid)
        data = self.get(rid) or {}
        out = {"detail": detail, "signals": None, "video": None,
               "video_meta": None, "videos": [], "thumbs": []}
        sig_rel = str(data.get("signals_file") or "")
        if sig_rel:
            out["signals"] = self._safe_path(sig_rel)
        videos = []
        for item in (data.get("videos") or []):
            if not isinstance(item, dict):
                continue
            rel = str(item.get("file") or "")
            if not rel:
                continue
            path = self._safe_path(rel)
            if path is None:
                continue
            videos.append({
                "camera_id": str(item.get("camera_id") or ""),
                "name": str(item.get("name") or ""),
                "file": path,
                "meta": path.with_suffix(".video.json"),
                "status": str(item.get("status") or ""),
            })
        if not videos:
            video_rel = str(data.get("video_file") or "")
            if video_rel:
                video = self._safe_path(video_rel)
                if video is not None:
                    videos.append({"camera_id": "CAM1", "name": "主视角",
                                   "file": video,
                                   "meta": video.with_suffix(".video.json"),
                                   "status": str(data.get("video_status") or "")})
        out["videos"] = videos
        if videos:
            out["video"] = videos[0]["file"]
            out["video_meta"] = videos[0]["meta"]
        thumbs_dir = self._thumbs_dir(rid)
        if thumbs_dir is not None and thumbs_dir.is_dir():
            try:
                out["thumbs"] = sorted(thumbs_dir.glob("*.jpg"))
            except OSError:
                pass
        return out

    def cleanup_stale_parts(self, hours: float = 6.0) -> int:
        """清掉崩溃/断电留下的 .part 标记和对应半成品（启动时调用）。"""
        removed = 0
        cutoff = datetime.now().timestamp() - max(0.0, float(hours)) * 3600
        for path in self.root.glob("*/*.part"):
            try:
                if path.stat().st_mtime >= cutoff:
                    continue
                path.unlink()
                removed += 1
            except OSError:
                pass
        return removed

    def update_record(self, record_id: str, fields: dict) -> bool:
        """补写详情字段（录像收尾状态等）；索引保持只追加。"""
        detail = self.detail_path(record_id)
        if detail is None:
            return False
        try:
            with open(detail, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            data.update(fields or {})
            self._atomic_json(detail, data)
            return True
        except (OSError, json.JSONDecodeError):
            return False

    def update_record_video(self, record_id: str, camera_id: str,
                            fields: dict) -> bool:
        """按视角补写录像状态；主视角同时镜像旧的 video_* 标量字段。"""
        detail = self.detail_path(record_id)
        if detail is None:
            return False
        cid = str(camera_id or "")
        try:
            with open(detail, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            videos = data.get("videos")
            if not isinstance(videos, list):
                videos = []
            entry = None
            for item in videos:
                if isinstance(item, dict) and str(item.get("camera_id")) == cid:
                    entry = item
                    break
            if entry is None:
                entry = {"camera_id": cid, "name": cid,
                         "file": str(fields.get("file") or ""),
                         "status": "", "start_s": 0.0, "end_s": 0.0}
                videos.append(entry)
            entry.update(fields or {})
            for src, dst in (("video_status", "status"),
                             ("video_end_s", "end_s"),
                             ("video_start_s", "start_s"),
                             ("video_frames", "frames"),
                             ("video_bytes", "bytes"),
                             ("video_error", "error")):
                if src in (fields or {}):
                    entry[dst] = fields[src]
            data["videos"] = videos
            if videos and str(videos[0].get("camera_id")) == cid:
                # 兼容旧的单视频字段
                data.update({k: v for k, v in (fields or {}).items()
                             if k.startswith("video_") or k == "video_file"})
            self._atomic_json(detail, data)
            return True
        except (OSError, json.JSONDecodeError):
            return False

    def bundle_estimate(self, records: list[dict], include_video: bool = True) -> dict:
        """批量导出前的体积/文件数估算（不读大文件，只 stat）。"""
        info = {"records": 0, "files": 0, "bytes": 0, "videos": 0,
                "missing_videos": 0, "recording": 0}
        for row in records or []:
            rid = str(row.get("id") or "")
            if not rid:
                continue
            info["records"] += 1
            detail = self._safe_path(row.get("detail")) or self.detail_path(rid)
            if detail and Path(detail).is_file():
                info["files"] += 1
                info["bytes"] += Path(detail).stat().st_size
            sig_rel = str(row.get("signals_file") or "")
            if sig_rel:
                sig = self._safe_path(sig_rel)
                if sig is not None and sig.is_file():
                    info["files"] += 1
                    info["bytes"] += sig.stat().st_size
            if not include_video:
                continue
            for ve in self._video_entries(row, row):
                video = self._safe_path(ve.get("rel"))
                if video is None:
                    continue
                marker = Path(str(video) + ".part")
                if marker.exists():
                    info["recording"] += 1
                    info["missing_videos"] += 1
                elif video.is_file():
                    info["videos"] += 1
                    info["files"] += 1
                    info["bytes"] += video.stat().st_size
                    side = video.with_suffix(".video.json")
                    if side.is_file():
                        info["files"] += 1
                        info["bytes"] += side.stat().st_size
                else:
                    info["missing_videos"] += 1
        return info

    # ------------------------------------------------------------ 批量导出
    def export_bundle(self, records: list[dict], path: str | Path,
                      include_video: bool = True,
                      filters: dict | None = None, ctx=None) -> dict:
        """把筛选出的记录打成完整数据包（ZIP）。

        包内结构::

            manifest.json
            records/<id>.json
            records/<id>.csv
            videos/<id>.mp4
            videos/<id>.video.json

        录像正在写入（存在 ``<id>.mp4.part``）时跳过该段录像，但记录本身照常导出。
        """
        rows = list(records or [])
        target = Path(path)
        fd, tmp_name = tempfile.mkstemp(prefix="scope_bundle_", suffix=".zip")
        os.close(fd)
        tmp = Path(tmp_name)
        items: list[tuple[Path, str, str, str, int]] = []
        skipped = 0
        for row in rows:
            rid = str(row.get("id") or "")
            if not rid:
                skipped += 1
                continue
            detail = self.detail_path(rid)
            if detail is None:
                skipped += 1
                continue
            try:
                with open(detail, "r", encoding="utf-8") as fh:
                    detail_data = json.load(fh)
            except (OSError, json.JSONDecodeError):
                detail_data = {}
            items.append((detail, f"records/{rid}.json", "detail", rid,
                          zipfile.ZIP_DEFLATED))
            sig_rel = str(row.get("signals_file")
                          or detail_data.get("signals_file") or "")
            if sig_rel:
                sig = self._safe_path(sig_rel)
                if sig is not None and sig.is_file():
                    items.append((sig, f"records/{rid}.csv", "signals", rid,
                                  zipfile.ZIP_DEFLATED))
            thumbs = self._thumbs_dir(rid)
            if thumbs is not None and thumbs.is_dir():
                try:
                    for thumb in sorted(thumbs.glob("*.jpg")):
                        items.append((thumb,
                                      f"records/{rid}.thumbs/{thumb.name}",
                                      "thumb", rid, zipfile.ZIP_DEFLATED))
                except OSError:
                    pass
            if not include_video:
                continue
            entries = self._video_entries(row, detail_data)
            primary_cam = (entries[0]["camera_id"] if entries else "")
            for ve in entries:
                video = self._safe_path(ve.get("rel"))
                if video is None:
                    continue
                marker = Path(str(video) + ".part")
                if marker.exists() or not video.is_file():
                    continue
                if str(ve["camera_id"]) == primary_cam:
                    arc = f"videos/{rid}.mp4"
                    meta_arc = f"videos/{rid}.video.json"
                else:
                    arc = f"videos/{rid}.{ve['camera_id']}.mp4"
                    meta_arc = f"videos/{rid}.{ve['camera_id']}.video.json"
                items.append((video, arc, "video", rid, zipfile.ZIP_STORED))
                side = video.with_suffix(".video.json")
                if side.is_file():
                    items.append((side, meta_arc, "video_meta", rid,
                                  zipfile.ZIP_DEFLATED))

        total_bytes = 0
        for src, _arc, _kind, _rid, _comp in items:
            try:
                total_bytes += src.stat().st_size
            except OSError:
                pass
        manifest_files = []
        copied = 0
        reported = -1
        videos = 0
        try:
            with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
                for src, arc, kind, rid, comp in items:
                    if ctx is not None and ctx.cancelled():
                        return {"ok": False, "error": "已取消"}
                    try:
                        st = src.stat()
                        size = int(st.st_size)
                        date_time = datetime.fromtimestamp(st.st_mtime).timetuple()[:6]
                    except (OSError, ValueError):
                        size = 0
                        date_time = datetime.now().timetuple()[:6]
                    info = zipfile.ZipInfo(arc, date_time=date_time)
                    info.compress_type = comp
                    info.external_attr = 0o600 << 16
                    digest = hashlib.sha256()
                    written = 0
                    with open(src, "rb") as fh, zf.open(info, "w") as dst:
                        while True:
                            chunk = fh.read(1024 * 1024)
                            if not chunk:
                                break
                            dst.write(chunk)
                            digest.update(chunk)
                            written += len(chunk)
                            copied += len(chunk)
                            if ctx is not None and total_bytes > 0:
                                pct = min(99.0, copied / total_bytes * 100.0)
                                if int(pct) != reported and int(pct) % 2 == 0:
                                    reported = int(pct)
                                    ctx.progress(pct, f"打包 {arc}")
                    manifest_files.append({
                        "arc": arc, "kind": kind, "id": rid,
                        "size": written, "sha256": digest.hexdigest(),
                    })
                    if kind == "video":
                        videos += 1
                manifest = {
                    "format": "scope.records", "version": 1, "schema": 2,
                    "app": "SCOPE",
                    "created_at": datetime.now().astimezone().isoformat(
                        timespec="seconds"),
                    "filters": dict(filters or {}),
                    "record_count": len({item[3] for item in items
                                         if item[2] == "detail"}),
                    "video_count": videos,
                    "thumb_count": sum(1 for item in items
                                       if item[2] == "thumb"),
                    "file_count": len(manifest_files),
                    "total_bytes": total_bytes,
                    "files": manifest_files,
                }
                zf.writestr("manifest.json", json.dumps(
                    manifest, ensure_ascii=False, indent=2))
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                target.unlink()
            shutil.move(str(tmp), str(target))
            return {"ok": True, "path": str(target),
                    "records": manifest["record_count"],
                    "videos": videos, "files": len(manifest_files),
                    "bytes": total_bytes, "skipped": skipped}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    # ------------------------------------------------------------ 批量导入
    def _check_member_hash(self, raw: bytes, manifest_files: dict,
                           arc: str) -> bool:
        expected = str((manifest_files.get(arc) or {}).get("sha256") or "")
        if not expected:
            return True
        return hashlib.sha256(raw).hexdigest() == expected

    @staticmethod
    def _member_name(names: set[str], rid: str, kind: str) -> str:
        candidates = {
            "detail": [f"records/{rid}.json", f"{rid}.json"],
            "signals": [f"records/{rid}.csv", f"{rid}.csv"],
            "video": [f"videos/{rid}.mp4", f"{rid}.mp4"],
            "video_meta": [f"videos/{rid}.video.json",
                           f"{rid}.video.json"],
        }.get(kind, [])
        for name in candidates:
            if name in names:
                return name
        # 兼容按日期目录打包的包：.../<id>.json
        suffix = candidates[0].split("/")[-1] if candidates else ""
        for name in names:
            if suffix and name.endswith("/" + suffix):
                return name
        return ""

    @staticmethod
    def _video_entries(row: dict, data: dict) -> list[dict]:
        """记录的录像清单；旧记录由 video_file 合成单路。"""
        raw = (data or {}).get("videos") or (row or {}).get("videos") or []
        out: list[dict] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            rel = str(item.get("file") or "")
            if not rel:
                continue
            out.append({"camera_id": str(item.get("camera_id") or ""),
                        "name": str(item.get("name") or ""),
                        "rel": rel})
        if not out:
            rel = str((data or {}).get("video_file")
                      or (row or {}).get("video_file") or "")
            if rel:
                out.append({"camera_id": "CAM1", "name": "主视角",
                            "rel": rel})
        return out

    def _video_members(self, names: set[str], rid: str,
                       errors: list | None = None) -> list[tuple]:
        """数据包内某条记录的全部视角录像：[(camera_id, video_arc, meta_arc)]。"""
        out: list[tuple] = []
        prefix = f"videos/{rid}"
        for name in sorted(names):
            if not name.startswith(prefix) or not name.endswith(".mp4"):
                continue
            base = name[len("videos/"):-4]
            rest = base[len(rid):].lstrip(".")
            cam = _safe_camera_id(rest or "CAM1")
            if not cam:
                if errors is not None:
                    errors.append(f"{name}: 非法相机 ID")
                continue
            meta = f"videos/{base}.video.json"
            out.append((cam, name, meta if meta in names else ""))
        if not out:
            vid = self._member_name(names, rid, "video")
            if vid:
                meta = self._member_name(names, rid, "video_meta")
                out.append(("CAM1", vid, meta))
        out.sort(key=lambda item: (0 if item[1] == f"videos/{rid}.mp4" else 1,
                                   item[0]))
        return out

    def _record_file_paths(self, rid: str) -> list[Path]:
        """一条记录可能占用的所有文件（详情/CSV/录像/旁车/.part）。"""
        data = self.get(rid) or {}
        paths: list[Path] = []

        def add(path: Path | None) -> None:
            if path is None or path in paths:
                return
            if self._inside(path):
                paths.append(path)

        detail = self.detail_path(rid)
        if detail is not None:
            add(detail)
            stem = detail.with_suffix("")
            add(stem.with_suffix(".csv"))
            add(stem.with_suffix(".mp4"))
            add(stem.with_suffix(".video.json"))
            add(Path(str(stem) + ".mp4.part"))
            thumbs = self._thumbs_dir(rid)
            if thumbs is not None and thumbs.is_dir():
                try:
                    for thumb in thumbs.glob("*.jpg"):
                        add(thumb)
                except OSError:
                    pass
        if len(rid) >= 8 and rid[:8].isdigit():
            folder = self.root / rid[:8]
            for suffix in (".json", ".csv", ".mp4", ".video.json", ".mp4.part"):
                add(folder / f"{rid}{suffix}")
            try:
                for pattern in (f"{rid}.mp4", f"{rid}.*.mp4",
                                f"{rid}.video.json", f"{rid}.*.video.json",
                                f"{rid}.mp4.part", f"{rid}.*.mp4.part"):
                    for path in folder.glob(pattern):
                        add(path)
            except OSError:
                pass
        for key in ("signals_file", "video_file"):
            add(self._safe_path(str(data.get(key) or "")))
        vrel = str(data.get("video_file") or "")
        if vrel:
            video = self._safe_path(vrel)
            if video is not None:
                add(video.with_suffix(".video.json"))
                add(Path(str(video) + ".part"))
        for item in (data.get("videos") or []):
            if not isinstance(item, dict):
                continue
            video = self._safe_path(str(item.get("file") or ""))
            if video is None:
                continue
            add(video)
            add(video.with_suffix(".video.json"))
            add(Path(str(video) + ".part"))
        return paths

    def _remove_record_files(self, rid: str) -> None:
        for path in self._record_file_paths(rid):
            try:
                if path.is_file():
                    path.unlink()
            except OSError:
                pass

    def _backup_record_files(self, rid: str, backup_dir: Path) -> list[tuple]:
        """覆盖导入前把旧文件移到同卷备份；失败时回滚已移动的部分。"""
        backed: list[tuple[Path, Path]] = []
        try:
            for path in self._record_file_paths(rid):
                if not path.is_file():
                    continue
                rel = path.resolve().relative_to(self.root.resolve())
                dest = backup_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(path, dest)
                except OSError:
                    shutil.move(str(path), str(dest))
                backed.append((path, dest))
        except Exception:
            self._restore_record_files(backed)
            raise
        return backed

    @staticmethod
    def _restore_record_files(backed: list[tuple]) -> None:
        for orig, bak in reversed(backed):
            if not bak.is_file():
                continue
            try:
                orig.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(bak, orig)
                except OSError:
                    shutil.move(str(bak), str(orig))
            except OSError:
                pass

    @staticmethod
    def _move_replace(src: str | Path, dst: str | Path) -> None:
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(src, dst)          # 同卷原子替换
        except OSError:
            # 跨盘时 os.replace 会失败；退回复制再删除
            try:
                if dst.exists():
                    dst.unlink()
                shutil.move(str(src), str(dst))
            except OSError:
                raise

    @staticmethod
    def _new_record_id(rid: str) -> str:
        date = rid[:8] if len(rid) >= 8 and rid[:8].isdigit() \
            else datetime.now().strftime("%Y%m%d")
        return f"{date}-{datetime.now():%H%M%S}-{uuid.uuid4().hex[:4]}"

    def preview_bundle(self, path: str | Path) -> dict:
        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = set(zf.namelist())
                sizes = {i.filename: i.file_size for i in zf.infolist()}
                if sum(sizes.values()) > _MAX_BUNDLE_BYTES or any(
                        size > _MAX_MEMBER_BYTES for size in sizes.values()):
                    return {"ok": False, "error": "数据包解压体积过大"}
                manifest = {}
                if "manifest.json" in names:
                    manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                details = [n for n in names
                           if n.startswith("records/") and n.endswith(".json")
                           and not n.endswith(".video.json")]
                videos = [n for n in names
                          if n.startswith("videos/") and n.endswith(".mp4")]
                return {"ok": True, "records": int(manifest.get("record_count")
                                                   or len(details)),
                        "videos": int(manifest.get("video_count") or len(videos)),
                        "bytes": int(manifest.get("total_bytes") or 0),
                        "format": str(manifest.get("format") or "")}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def import_bundle(self, path: str | Path, policy: str = "skip",
                      ctx=None, reindex: bool = True) -> dict:
        """导入完整数据包；同一 ID 支持跳过/覆盖/另存为新记录。"""
        policy = str(policy or "skip").lower()
        if policy not in ("skip", "overwrite", "new"):
            policy = "skip"
        stats = {"ok": False, "imported": 0, "skipped": 0,
                 "overwritten": 0, "renamed": 0, "videos": 0, "thumbs": 0,
                 "errors": [], "date_min": "", "date_max": ""}
        days: set[str] = set()
        try:
            zf = zipfile.ZipFile(path, "r")
        except Exception as exc:
            return {**stats, "error": f"无法打开数据包：{exc}"}
        with zf:
            names = set(zf.namelist())
            sizes = {i.filename: i.file_size for i in zf.infolist()}
            if sum(sizes.values()) > _MAX_BUNDLE_BYTES or any(
                    size > _MAX_MEMBER_BYTES for size in sizes.values()):
                return {**stats, "error": "数据包解压体积过大，已拒绝"}
            manifest = {}
            if "manifest.json" in names:
                if sizes.get("manifest.json", 0) > _MAX_TEXT_BYTES:
                    return {**stats, "error": "manifest.json 过大"}
                try:
                    manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                except Exception as exc:
                    return {**stats, "error": f"manifest.json 损坏：{exc}"}
            if manifest and manifest.get("format") not in (None, "scope.records"):
                return {**stats, "error": "不是 SCOPE 记录数据包"}
            manifest_files = {str(f.get("arc")): f
                              for f in (manifest.get("files") or [])
                              if isinstance(f, dict)}
            details = sorted(n for n in names
                             if n.startswith("records/") and n.endswith(".json")
                             and not n.endswith(".video.json"))
            if not details:
                return {**stats, "error": "数据包里没有 records/*.json"}
            existing = {
                str(r.get("id")) for r in self._load_index(force=True)
                if r.get("id") and r.get("detail")
                and (self._safe_path(r.get("detail")) is not None)
                and self._safe_path(r.get("detail")).is_file()
            }
            total = len(details)
            for index, arc in enumerate(details, start=1):
                if ctx is not None and ctx.cancelled():
                    if reindex:
                        try:
                            self.reindex()
                        except OSError:
                            pass
                    return {**stats, "error": "已取消"}
                if sizes.get(arc, 0) > _MAX_TEXT_BYTES:
                    stats["errors"].append(f"{arc}: 详情文件过大")
                    continue
                raw = zf.read(arc)
                if not self._check_member_hash(raw, manifest_files, arc):
                    stats["errors"].append(f"{arc}: 校验和不匹配")
                    continue
                try:
                    data = json.loads(raw.decode("utf-8-sig"))
                except Exception as exc:
                    stats["errors"].append(f"{arc}: JSON 损坏 {exc}")
                    continue
                if not isinstance(data, dict):
                    stats["errors"].append(f"{arc}: 不是记录对象")
                    continue
                rid = _safe_record_id(data.get("id") or Path(arc).stem)
                if not rid:
                    stats["errors"].append(f"{arc}: 非法记录 ID")
                    continue
                exists = rid in existing or self.detail_path(rid) is not None
                if exists and policy == "skip":
                    stats["skipped"] += 1
                    continue
                new_rid = rid
                if exists and policy == "new":
                    new_rid = self._new_record_id(rid)
                    while new_rid in existing:
                        new_rid = self._new_record_id(rid)
                    stats["renamed"] += 1
                if not _safe_record_id(new_rid):
                    stats["errors"].append(f"{arc}: 无法生成安全记录 ID")
                    continue
                created = str(data.get("created_at") or "")
                day = created[:10].replace("-", "") if len(created) >= 10 else ""
                if len(day) != 8 or not day.isdigit():
                    day = new_rid[:8] if new_rid[:8].isdigit() \
                        else datetime.now().strftime("%Y%m%d")
                sig_arc = self._member_name(names, rid, "signals")
                video_members = self._video_members(names, rid, stats["errors"])
                thumb_prefix = f"records/{rid}.thumbs/"
                thumb_members = sorted(
                    n for n in names
                    if n.startswith(thumb_prefix) and n.endswith(".jpg"))
                self.root.mkdir(parents=True, exist_ok=True)
                stage = Path(tempfile.mkdtemp(
                    prefix=".import_", dir=str(self.root)))
                backup_dir: Path | None = None
                backed: list[tuple] = []
                new_paths: list[Path] = []
                try:
                    if sig_arc:
                        if sizes.get(sig_arc, 0) > _MAX_TEXT_BYTES:
                            stats["errors"].append(f"{sig_arc}: 信号文件过大")
                            continue
                        raw_sig = zf.read(sig_arc)
                        if not self._check_member_hash(raw_sig, manifest_files, sig_arc):
                            stats["errors"].append(f"{sig_arc}: 校验和不匹配")
                            continue
                        (stage / "signals.csv").write_bytes(raw_sig)
                    thumbs_stage = stage / "thumbs"
                    for thumb_arc in thumb_members:
                        name = Path(thumb_arc).name
                        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.jpg", name):
                            stats["errors"].append(f"{thumb_arc}: 非法文件名")
                            continue
                        if sizes.get(thumb_arc, 0) > _MAX_MEMBER_BYTES:
                            stats["errors"].append(f"{thumb_arc}: 缩略图过大")
                            continue
                        raw_thumb = zf.read(thumb_arc)
                        if not self._check_member_hash(raw_thumb, manifest_files,
                                                       thumb_arc):
                            stats["errors"].append(f"{thumb_arc}: 校验和不匹配")
                            continue
                        thumbs_stage.mkdir(parents=True, exist_ok=True)
                        (thumbs_stage / name).write_bytes(raw_thumb)
                    for cam_id, vid_arc, meta_arc in video_members:
                        if sizes.get(vid_arc, 0) > _MAX_MEMBER_BYTES:
                            stats["errors"].append(f"{vid_arc}: 录像文件过大")
                            continue
                        raw_hash = str((manifest_files.get(vid_arc) or {})
                                       .get("sha256") or "")
                        digest = hashlib.sha256()
                        stage_v = stage / f"video_{cam_id}.mp4"
                        with zf.open(vid_arc, "r") as src, open(stage_v, "wb") as dst:
                            while True:
                                chunk = src.read(1024 * 1024)
                                if not chunk:
                                    break
                                dst.write(chunk)
                                digest.update(chunk)
                                if ctx is not None and ctx.cancelled():
                                    if reindex:
                                        try:
                                            self.reindex()
                                        except OSError:
                                            pass
                                    return {**stats, "error": "已取消"}
                        if raw_hash and digest.hexdigest() != raw_hash:
                            stats["errors"].append(f"{vid_arc}: 校验和不匹配")
                            stage_v.unlink(missing_ok=True)
                            continue
                        if meta_arc:
                            if sizes.get(meta_arc, 0) > _MAX_TEXT_BYTES:
                                stats["errors"].append(f"{meta_arc}: 录像元数据过大")
                            else:
                                raw_meta = zf.read(meta_arc)
                                if self._check_member_hash(raw_meta, manifest_files, meta_arc):
                                    (stage / f"video_{cam_id}.json").write_bytes(raw_meta)
                                else:
                                    stats["errors"].append(
                                        f"{meta_arc}: 校验和不匹配（录像仍保留）")
                    # 覆盖前先把旧文件移到同卷备份；新记录全部落盘后再删备份。
                    # 中途失败会回滚，不会出现“旧记录先被删、新记录没写成”。
                    if exists and policy == "overwrite":
                        backup_dir = Path(tempfile.mkdtemp(
                            prefix=".backup_", dir=str(self.root)))
                        backed = self._backup_record_files(rid, backup_dir)
                        existing.discard(rid)
                        stats["overwritten"] += 1
                    folder = self.root / day
                    folder.mkdir(parents=True, exist_ok=True)
                    final_csv = folder / f"{new_rid}.csv"
                    if (stage / "signals.csv").exists():
                        self._move_replace(stage / "signals.csv", final_csv)
                        new_paths.append(final_csv)
                        data["signals_file"] = f"{day}/{new_rid}.csv"
                    else:
                        old_sig = str(data.get("signals_file") or "")
                        data["signals_file"] = ""
                        if old_sig:
                            data["signals_original_file"] = old_sig
                    old_videos = {str(v.get("camera_id") or ""): v
                                  for v in (data.get("videos") or [])
                                  if isinstance(v, dict)}
                    imported_videos = []
                    primary_cam = (video_members[0][0] if video_members else "")
                    for cam_id, _vid_arc, _meta_arc in video_members:
                        stage_v = stage / f"video_{cam_id}.mp4"
                        if not stage_v.is_file():
                            continue
                        if cam_id == primary_cam:
                            final_video = folder / f"{new_rid}.mp4"
                        else:
                            final_video = folder / f"{new_rid}.{cam_id}.mp4"
                        self._move_replace(stage_v, final_video)
                        new_paths.append(final_video)
                        rel = f"{day}/{final_video.name}"
                        old = old_videos.get(cam_id) or {}
                        imported_videos.append({
                            "camera_id": cam_id,
                            "name": str(old.get("name") or cam_id),
                            "file": rel, "status": "saved",
                            "start_s": float(old.get("start_s") or 0.0),
                            "end_s": float(old.get("end_s") or 0.0),
                        })
                        meta_src = stage / f"video_{cam_id}.json"
                        if meta_src.exists():
                            try:
                                side = json.loads(
                                    meta_src.read_text(encoding="utf-8"))
                                side["file"] = final_video.name
                                side["path"] = str(final_video)
                                side["token"] = new_rid
                                sidecar = final_video.with_suffix(".video.json")
                                new_paths.append(sidecar)
                                sidecar.write_text(
                                    json.dumps(side, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
                            except Exception:
                                pass
                        stats["videos"] += 1
                    if imported_videos:
                        data["videos"] = imported_videos
                        data["video_file"] = imported_videos[0]["file"]
                        data["video_status"] = "saved"
                    else:
                        old_video = str(data.get("video_file") or "")
                        data["video_file"] = ""
                        data["videos"] = []
                        if old_video:
                            data["video_original_file"] = old_video
                            data["video_status"] = "missing"
                        else:
                            data["video_status"] = "none"
                    imported_thumbs: set[str] = set()
                    thumbs_stage = stage / "thumbs"
                    if thumbs_stage.is_dir():
                        final_thumbs = Path(
                            str((folder / f"{new_rid}.json").with_suffix(""))
                            + ".thumbs")
                        final_thumbs.mkdir(parents=True, exist_ok=True)
                        for thumb_src in sorted(thumbs_stage.glob("*.jpg")):
                            dest = final_thumbs / thumb_src.name
                            self._move_replace(thumb_src, dest)
                            new_paths.append(dest)
                            imported_thumbs.add(thumb_src.name)
                        stats["thumbs"] += len(imported_thumbs)
                    for step in (data.get("steps") or []):
                        if not isinstance(step, dict) or not step.get("thumb"):
                            continue
                        name = Path(str(step.get("thumb"))).name
                        if name in imported_thumbs:
                            step["thumb"] = f"{day}/{new_rid}.thumbs/{name}"
                        else:
                            for key in ("thumb", "thumb_t", "thumb_kind",
                                        "thumb_fallback"):
                                step.pop(key, None)
                    data["id"] = new_rid
                    data["schema"] = max(2, int(data.get("schema") or 1))
                    data["imported_at"] = datetime.now().astimezone().isoformat(
                        timespec="seconds")
                    data["import_source"] = Path(path).name
                    detail_path = folder / f"{new_rid}.json"
                    new_paths.extend([detail_path,
                                      Path(str(detail_path) + ".tmp")])
                    self._atomic_json(detail_path, data)
                    existing.add(new_rid)
                    days.add(day)
                    stats["imported"] += 1
                except Exception as exc:
                    for path in new_paths:
                        try:
                            path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    self._restore_record_files(backed)
                    stats["errors"].append(
                        f"{rid}: 导入失败，已恢复旧记录：{exc}")
                    if reindex:
                        try:
                            self.reindex()
                        except OSError:
                            pass
                finally:
                    if backup_dir is not None:
                        shutil.rmtree(backup_dir, ignore_errors=True)
                    shutil.rmtree(stage, ignore_errors=True)
                if ctx is not None:
                    ctx.progress(index / total * 100.0,
                                 f"导入 {index}/{total} 条记录")
        if days:
            lo, hi = min(days), max(days)
            stats["date_min"] = f"{lo[:4]}-{lo[4:6]}-{lo[6:]}"
            stats["date_max"] = f"{hi[:4]}-{hi[4:6]}-{hi[6:]}"
        if reindex:
            try:
                self.reindex()
            except OSError as exc:
                stats["errors"].append(f"重建索引失败：{exc}")
        stats["ok"] = True
        return stats

    def import_bundles(self, paths: list[str | Path], policy: str = "skip",
                       ctx=None) -> dict:
        """一次导入多个完整数据包；只重建一次索引。"""
        stats = {"ok": False, "imported": 0, "skipped": 0,
                 "overwritten": 0, "renamed": 0, "videos": 0, "thumbs": 0,
                 "errors": [], "date_min": "", "date_max": ""}
        items = list(paths or [])
        if not items:
            return {**stats, "error": "没有选择数据包"}
        total = len(items)
        for index, path in enumerate(items, start=1):
            if ctx is not None and ctx.cancelled():
                try:
                    self.reindex()
                except OSError:
                    pass
                return {**stats, "error": "已取消"}
            one = self.import_bundle(path, policy, None, reindex=False)
            if not one.get("ok"):
                stats["errors"].append(
                    f"{Path(path).name}: {one.get('error') or '导入失败'}")
            else:
                for key in ("imported", "skipped", "overwritten", "renamed",
                            "videos", "thumbs"):
                    stats[key] += int(one.get(key) or 0)
                stats["errors"].extend(one.get("errors") or [])
                dmin, dmax = str(one.get("date_min") or ""), str(one.get("date_max") or "")
                if dmin and (not stats["date_min"] or dmin < stats["date_min"]):
                    stats["date_min"] = dmin
                if dmax and (not stats["date_max"] or dmax > stats["date_max"]):
                    stats["date_max"] = dmax
            if ctx is not None:
                ctx.progress(index / total * 100.0,
                             f"导入 {index}/{total} 个数据包")
        try:
            self.reindex()
        except OSError as exc:
            stats["errors"].append(f"重建索引失败：{exc}")
        stats["ok"] = True
        return stats

    # ------------------------------------------------------------ 查询
    def _filtered(self, date_from: str = "", date_to: str = "",
                  station_id: str = "", recipe_id: str = "", result: str = "",
                  query: str = "") -> list[dict]:
        rows = self._load_index()
        needle = (query or "").lower()
        out = []
        for row in rows:
            created = str(row.get("created_at") or "")
            day = created[:10]
            if date_from and day and day < date_from:
                continue
            if date_to and day and day > date_to:
                continue
            if station_id and str(row.get("station_id")) != station_id:
                continue
            if recipe_id and str(row.get("recipe_id")) != recipe_id:
                continue
            if result and effective_result(row) != result:
                continue
            if needle:
                hay = " ".join(str(row.get(k, "")) for k in
                               ("id", "station_id", "station_name", "recipe_id",
                                "recipe_name", "source", "operator",
                                "operator_id", "shift", "shift_id",
                                "manual_by", "manual_by_ids", "manual_shifts",
                                "manual_reasons", "manual_reason_codes"))
                if needle not in hay.lower():
                    continue
            out.append(row)
        out.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
        return out

    def list_records(self, date_from: str = "", date_to: str = "",
                     station_id: str = "", recipe_id: str = "", result: str = "",
                     query: str = "", limit: int = 500,
                     offset: int = 0) -> list[dict]:
        rows = self._filtered(date_from, date_to, station_id, recipe_id,
                              result, query)
        start = max(0, int(offset or 0))
        if limit:
            return rows[start:start + max(1, int(limit))]
        return rows[start:]

    def count_records(self, date_from: str = "", date_to: str = "",
                      station_id: str = "", recipe_id: str = "",
                      result: str = "", query: str = "") -> int:
        return len(self._filtered(date_from, date_to, station_id, recipe_id,
                                  result, query))

    def get(self, record_id: str) -> dict | None:
        for row in self._load_index():
            if str(row.get("id")) == str(record_id):
                path = self._safe_path(row.get("detail"))
                if path is None:
                    return None
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                except (OSError, json.JSONDecodeError):
                    return None
                data["_entry"] = row
                return data
        return None

    def signals(self, record_id: str) -> list[dict]:
        for row in self._load_index():
            if str(row.get("id")) != str(record_id):
                continue
            rel = str(row.get("signals_file") or "")
            if not rel:
                return []
            path = self._safe_path(rel)
            if path is None:
                return []
            try:
                with open(path, "r", encoding="utf-8-sig", newline="") as fh:
                    return [{k: _coerce(v) for k, v in r.items()}
                            for r in csv.DictReader(fh)]
            except OSError:
                return []
        return []

    def stats(self, records: list[dict]) -> dict:
        results = [effective_result(r) for r in records]
        ok = results.count("ok")
        ng = results.count("ng")
        partial = results.count("partial")
        incomplete = results.count("incomplete")
        idle = results.count("idle")
        aborted = len(records) - ok - ng - idle      # 含未知历史值
        completed = ok + ng
        sample = len(records) - idle
        # 节拍只统计正常结束的轮次（OK/NG）；中断、未完成、试跑都不算节拍
        cycles = [float(r.get("cycle_time_s") or 0.0)
                  for r, res in zip(records, results)
                  if res in ("ok", "ng")
                  and float(r.get("cycle_time_s") or 0.0) > 0]
        step_values: dict[str, list[float]] = {}
        ng_reasons: dict[str, int] = {}
        for row in records[:120]:                 # 统计只抽最近 120 条，避免卡 UI
            if effective_result(row) == "idle":    # 索引就能判，先跳过省一次读盘
                continue
            data = self.get(str(row.get("id")))
            if not data:
                continue
            res = effective_result(data)
            if res == "idle":                     # 详情比索引旧时的兜底
                continue
            for step in data.get("steps") or []:
                name = str(step.get("name") or step.get("id") or "?")
                elapsed = float(step.get("elapsed") or 0.0)
                if elapsed > 0:
                    step_values.setdefault(name, []).append(elapsed)
                if (str(step.get("status")) == "ng" or step.get("tolerated")
                        or step.get("forced")):
                    ng_reasons[name] = ng_reasons.get(name, 0) + 1
            if res in ("partial", "incomplete"):
                label = "中断" if res == "partial" else "未完成"
                ng_reasons[label] = ng_reasons.get(label, 0) + 1
        per_step = {name: {"median": statistics.median(vals),
                           "p90": _percentile(vals, 90), "count": len(vals)}
                    for name, vals in step_values.items()}
        bins: list[dict] = []
        if cycles:
            lo, hi = min(cycles), max(cycles)
            if hi - lo < 1e-6:
                bins = [{"label": f"{lo:.0f}s", "count": len(cycles)}]
            else:
                n = 5
                width = (hi - lo) / n
                counts = [0] * n
                for value in cycles:
                    idx = min(n - 1, int((value - lo) / width))
                    counts[idx] += 1
                bins = [{"label": f"{lo + i * width:.0f}–{lo + (i + 1) * width:.0f}s",
                         "count": counts[i]} for i in range(n)]
        return {
            "count": len(records), "sample": sample,
            "ok": ok, "ng": ng, "completed": completed,
            "partial": aborted,          # 兼容界面“中断/未完成”合计
            "partial_only": partial, "incomplete": incomplete,
            "aborted": aborted, "idle": idle,
            "ok_rate": (ok / completed) if completed else 0.0,
            "abort_rate": (aborted / sample) if sample else 0.0,
            "cycle_median": statistics.median(cycles) if cycles else 0.0,
            "cycle_p90": _percentile(cycles, 90) if cycles else 0.0,
            "cycle_max": max(cycles) if cycles else 0.0,
            "per_step": per_step,
            "cycle_bins": bins,
            "ng_reasons": ng_reasons,
        }

    def last_run(self, station_id: str) -> str:
        for row in self._load_index():
            if str(row.get("station_id")) == str(station_id):
                return str(row.get("created_at") or "")
        return ""

    # ------------------------------------------------------------ 导出/清理
    def export_csv(self, records: list[dict], path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        max_steps = 0
        for row in records:
            data = self.get(str(row.get("id"))) or {}
            steps = data.get("steps") or []
            max_steps = max(max_steps, len(steps))
            item = {key: row.get(key, "") for key in SUMMARY_FIELDS}
            for key in ("manual_by", "manual_by_ids", "manual_shifts",
                        "manual_reasons", "manual_reason_codes"):
                value = item.get(key)
                if isinstance(value, (list, tuple)):
                    item[key] = "、".join(str(x) for x in value if x)
            item["result"] = effective_result(row)
            item["result_label"] = result_label(item["result"])
            for i, step in enumerate(steps, start=1):
                item[f"step{i}_name"] = step.get("name", "")
                item[f"step{i}_status"] = step.get("status", "")
                item[f"step{i}_start_s"] = step.get("started_at_s", "")
                item[f"step{i}_done_s"] = step.get("done_at_s", "")
                item[f"step{i}_elapsed_s"] = step.get("elapsed", "")
                item[f"step{i}_detail"] = step.get("detail", "")
                item[f"step{i}_manual"] = "是" if step.get("manual") else ""
                item[f"step{i}_manual_by"] = step.get("manual_by", "")
                item[f"step{i}_manual_by_id"] = step.get("manual_by_id", "")
                item[f"step{i}_manual_shift"] = step.get("manual_shift", "")
                item[f"step{i}_manual_shift_id"] = step.get("manual_shift_id", "")
                item[f"step{i}_manual_reason"] = step.get("manual_reason", "")
                item[f"step{i}_manual_reason_code"] = step.get(
                    "manual_reason_code", "")
                item[f"step{i}_manual_at_s"] = step.get("manual_at_s", "")
            rows.append(item)
        keys = list(SUMMARY_FIELDS) + ["result_label"]
        for i in range(1, max_steps + 1):
            keys += [f"step{i}_name", f"step{i}_status", f"step{i}_start_s",
                     f"step{i}_done_s", f"step{i}_elapsed_s", f"step{i}_detail",
                     f"step{i}_manual", f"step{i}_manual_by",
                     f"step{i}_manual_by_id", f"step{i}_manual_shift",
                     f"step{i}_manual_shift_id", f"step{i}_manual_reason",
                     f"step{i}_manual_reason_code", f"step{i}_manual_at_s"]
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in keys})
        return path

    def cleanup(self, days: int) -> int:
        days = max(0, int(days))
        if days <= 0:
            return 0
        cutoff = datetime.now().date() - timedelta(days=days)
        removed = 0
        for folder in list(self.root.iterdir()) if self.root.exists() else []:
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            try:
                stamp = datetime.strptime(folder.name, "%Y%m%d").date()
            except ValueError:
                continue
            if stamp >= cutoff:
                continue
            removed += len(list(folder.glob("*.json")))
            for path in folder.iterdir():
                try:
                    path.unlink()
                except OSError:
                    pass
            try:
                folder.rmdir()
            except OSError:
                pass
        keep = []
        for row in self._load_index(force=True):
            day = str(row.get("created_at") or "")[:10]
            try:
                if day and datetime.strptime(day, "%Y-%m-%d").date() < cutoff:
                    continue
            except ValueError:
                pass
            keep.append(row)
        tmp = self.index_path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            for row in keep:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(self.index_path)
        self._load_index(force=True)
        return removed


    # ------------------------------------------------------------ 存储治理
    def _remove_empty_dirs(self) -> int:
        removed = 0
        for folder in list(self.root.iterdir()) if self.root.exists() else []:
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            try:
                if not any(folder.iterdir()):
                    folder.rmdir()
                    removed += 1
            except OSError:
                pass
        return removed

    def storage_stats(self) -> dict:
        total = clip_bytes = thumbs_bytes = 0
        records = videos = csvs = thumbs = 0
        if self.root.exists():
            for dirpath, _dirs, files in os.walk(str(self.root)):
                for name in files:
                    path = Path(dirpath) / name
                    try:
                        size = path.stat().st_size
                    except OSError:
                        size = 0
                    total += size
                    if name.endswith(".mp4"):
                        videos += 1
                        clip_bytes += size
                    elif (name.endswith(".jpg")
                          and any(str(part).endswith(".thumbs")
                                  for part in Path(dirpath).parts)):
                        thumbs += 1
                        thumbs_bytes += size
                    elif name.endswith(".json") and not name.endswith(".video.json"):
                        records += 1
                    elif name.endswith(".csv"):
                        csvs += 1
        try:
            usage = shutil.disk_usage(str(self.root))
            free_gb = usage.free / 1e9
            disk_gb = usage.total / 1e9
        except OSError:
            free_gb = disk_gb = 0.0
        return {"records": records, "videos": videos, "csvs": csvs,
                "thumbs": thumbs, "thumbs_bytes": thumbs_bytes,
                "bytes": total, "clip_bytes": clip_bytes,
                "free_gb": free_gb, "disk_gb": disk_gb,
                "used_gb": total / 1e9}

    def _remove_row_files(self, row: dict) -> int:
        """按索引行直接删文件，避免逐条再查索引造成 O(n²)。"""
        rid = str(row.get("id") or "")
        paths: list[Path] = []

        def add(path: Path | None) -> None:
            if path is not None and path not in paths and self._inside(path):
                paths.append(path)

        detail = self._safe_path(row.get("detail"))
        if detail is not None and detail.is_file():
            add(detail)
            stem = detail.with_suffix("")
            add(stem.with_suffix(".csv"))
            add(stem.with_suffix(".mp4"))
            add(stem.with_suffix(".video.json"))
            add(Path(str(stem) + ".mp4.part"))
        for key in ("signals_file", "video_file"):
            add(self._safe_path(row.get(key)))
        video = self._safe_path(row.get("video_file"))
        if video is not None:
            add(video.with_suffix(".video.json"))
            add(Path(str(video) + ".part"))
        if rid and len(rid) >= 8 and rid[:8].isdigit():
            folder = self.root / rid[:8]
            for suffix in (".json", ".csv", ".mp4", ".video.json", ".mp4.part"):
                add(folder / f"{rid}{suffix}")
        freed = 0
        for path in paths:
            try:
                if path.is_file():
                    freed += path.stat().st_size
                    path.unlink()
            except OSError:
                pass
        detail = self._safe_path(row.get("detail"))
        thumbs = (Path(str(detail.with_suffix("")) + ".thumbs")
                  if detail is not None else None)
        if thumbs is not None and thumbs.is_dir():
            try:
                for thumb in thumbs.rglob("*"):
                    if thumb.is_file():
                        freed += thumb.stat().st_size
                shutil.rmtree(thumbs, ignore_errors=True)
            except OSError:
                pass
        return freed

    def cleanup_policy(self, ok_days: int = 0, ng_days: int = 0,
                       max_total_gb: float = 0.0, ctx=None) -> dict:
        """按结果分保留期清理，并可强制总量上限。

        OK 记录按 ok_days，NG/中断/未完成/试跑按 ng_days；0 表示该类不按时间清。
        max_total_gb > 0 时，超出后从最旧的 OK 记录开始删，NG 不主动删。
        """
        rows = list(self._load_index(force=True))
        today = datetime.now().date()
        cutoff_ok = today - timedelta(days=int(ok_days)) if int(ok_days or 0) > 0 else None
        cutoff_ng = today - timedelta(days=int(ng_days)) if int(ng_days or 0) > 0 else None
        removed = 0
        freed = 0
        remaining: list[dict] = []

        def _delete(row: dict) -> int:
            return self._remove_row_files(row)

        for index, row in enumerate(rows):
            if ctx is not None and ctx.cancelled():
                return {"ok": False, "error": "已取消", "removed": removed,
                        "freed_bytes": freed}
            created = str(row.get("created_at") or "")
            try:
                day = datetime.strptime(created[:10], "%Y-%m-%d").date()
            except ValueError:
                remaining.append(row)
                continue
            cutoff = cutoff_ok if str(row.get("result")) == "ok" else cutoff_ng
            if cutoff is not None and day < cutoff:
                freed += _delete(row)
                removed += 1
            else:
                remaining.append(row)
            if ctx is not None and index % 50 == 0 and rows:
                ctx.progress(index / len(rows) * 80.0, "按保留期清理")

        if float(max_total_gb or 0) > 0:
            stats = self.storage_stats()
            while stats["clip_bytes"] / 1e9 > float(max_total_gb):
                victims = [r for r in remaining if str(r.get("result")) == "ok"]
                if not victims:
                    break
                victims.sort(key=lambda r: str(r.get("created_at") or ""))
                victim = victims[0]
                remaining.remove(victim)
                freed += _delete(victim)
                removed += 1
                stats = self.storage_stats()
                if ctx is not None:
                    ctx.progress(80.0, "按总量上限清理")

        self._remove_empty_dirs()
        try:
            self.reindex()
        except OSError:
            pass
        stats = self.storage_stats()
        return {"ok": True, "removed": removed, "freed_bytes": freed,
                "stats": stats}

    def cleanup_orphans(self, part_hours: float = 6.0,
                        tmp_hours: float = 24.0,
                        min_age_s: float = 600.0) -> dict:
        """删除没有对应详情/录像的孤儿文件、过期 .part 和临时文件。

        ``min_age_s`` 保护刚落盘、详情还没写完的录像（引擎/导入进行中）。
        """
        now = time.time()
        removed = 0
        freed = 0
        for folder in list(self.root.iterdir()) if self.root.exists() else []:
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            names = {p.name for p in folder.iterdir() if p.is_file()}
            stems = {name[:-5] for name in names
                     if name.endswith(".json") and not name.endswith(".video.json")}
            for name in list(names):
                path = folder / name
                try:
                    age = now - path.stat().st_mtime
                    size = path.stat().st_size
                except OSError:
                    continue
                drop = False
                if name.endswith(".mp4.part") or name.endswith(".part"):
                    drop = age > part_hours * 3600
                elif name.endswith(".video.json"):
                    stem = name[:-len(".video.json")]
                    drop = f"{stem}.mp4" not in names and age > min_age_s
                elif name.endswith(".mp4"):
                    # 多视角次级录像名是 <record>.<CAM>.mp4；去掉相机后缀后
                    # 仍要能对上记录详情，否则启动清理会把 CAM2/CAM3 证据删掉
                    base = name[:-4]
                    drop = (base not in stems
                            and base.rsplit(".", 1)[0] not in stems
                            and age > min_age_s)
                elif name.endswith(".csv"):
                    base = name[:-4]
                    drop = (base not in stems
                            and base.rsplit(".", 1)[0] not in stems
                            and age > min_age_s)
                elif name.endswith(".tmp"):
                    drop = age > tmp_hours * 3600
                if not drop:
                    continue
                try:
                    path.unlink()
                    removed += 1
                    freed += size
                except OSError:
                    pass
            for sub in list(folder.iterdir()):
                if not sub.is_dir() or not sub.name.endswith(".thumbs"):
                    continue
                stem = sub.name[:-len(".thumbs")]
                if stem in stems:
                    continue
                try:
                    age = now - sub.stat().st_mtime
                except OSError:
                    continue
                if age <= min_age_s:
                    continue
                for thumb in sub.rglob("*"):
                    if thumb.is_file():
                        try:
                            freed += thumb.stat().st_size
                        except OSError:
                            pass
                shutil.rmtree(sub, ignore_errors=True)
                removed += 1
        self._remove_empty_dirs()
        return {"removed": removed, "freed_bytes": freed}

    @staticmethod
    def estimate_clip(clip_cfg: dict | None, cycle_s: float = 60.0,
                      cycles_per_day: int = 500) -> dict:
        """按分辨率/帧率/编码器粗估单件体积和日占用。"""
        cfg = dict(clip_cfg or {})
        try:
            scale = max(0.1, min(1.0, float(cfg.get("scale", 0.667))))
            fps = max(1.0, min(60.0, float(cfg.get("fps", 15.0))))
        except (TypeError, ValueError):
            scale, fps = 0.667, 15.0
        codec = str(cfg.get("codec", "auto") or "auto").lower()
        base_mbps = {"mp4v": 8.0, "libx264": 2.6}.get(codec, 2.2)
        mbps = base_mbps * (scale ** 2) * (fps / 15.0)
        mb_per_cycle = mbps * max(1.0, float(cycle_s)) / 8.0
        gb_per_day = mb_per_cycle * max(0, int(cycles_per_day)) / 1000.0
        return {"mb_per_cycle": mb_per_cycle, "gb_per_day": gb_per_day,
                "mbps": mbps, "cycle_s": cycle_s,
                "cycles_per_day": cycles_per_day}


class CycleRecorder:
    """把引擎产物补上工位/配方上下文后交给 RecordStore。"""

    def __init__(self, store: RecordStore, app_cfg: dict | None = None,
                 events: EventBus | None = None) -> None:
        self.store = store
        self.app_cfg = app_cfg or {}
        self.events = events

    def set_app_cfg(self, app_cfg: dict) -> None:
        self.app_cfg = app_cfg or {}

    def save(self, summary: dict, signals: list[dict] | None = None,
             station=None, recipe=None, calib=None) -> dict | None:
        data = dict(summary or {})
        if station is not None:
            data.setdefault("station_id", station.id)
            data.setdefault("station_name", station.name)
        if recipe is not None:
            data.setdefault("recipe_id", recipe.id)
            data.setdefault("recipe_name", recipe.name)
            data.setdefault("recipe_version", recipe.version)
            data.setdefault("recipe_revision", recipe.revision)
            data.setdefault("strict", bool(recipe.runtime.strict))
        if calib is not None:
            data.setdefault("calibration_id", calib.id)
        rec_cfg = self.app_cfg.get("records") or {}
        # 只在字段缺失时补默认值；空字符串是引擎在开件时锁定的真实结果，
        # 不能被保存时的实时配置覆盖（否则中途改设置会改写已开件身份）。
        data.setdefault("operator", str(rec_cfg.get("operator") or "").strip())
        data.setdefault("shift", str(rec_cfg.get("shift") or "").strip())
        data.setdefault("operator_id", "")
        data.setdefault("shift_id", "")
        try:
            entry = self.store.append(data, signals or [])
        except Exception as exc:
            if self.events is not None:
                self.events.error(f"记录写入失败：{exc}", source="RECORD", kind="write_failed")
            return None
        if self.events is not None:
            self.events.info(
                f"记录已保存 {entry.get('id')} · {result_label(entry.get('result'))}"
                f" · {float(entry.get('cycle_time_s') or 0):.1f}s",
                source="RECORD", kind="record_saved",
                station=str(entry.get("station_id") or ""),
                recipe=str(entry.get("recipe_id") or ""),
                record_id=str(entry.get("id") or ""))
        return entry


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * max(0.0, min(100.0, pct)) / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def export_clip(ctx, source: str | Path, start_s: float, end_s: float,
                target: str | Path) -> dict:
    """把记录的源时间段导出为 mp4（视频轨，不含音频）。

    先写 ASCII 临时文件再移动，避免 OpenCV 在中文输出路径上创建失败。
    """
    src = Path(str(source))
    if not src.is_file():
        return {"ok": False, "error": f"源视频不存在：{src}"}
    start_s = max(0.0, float(start_s or 0.0))
    end_s = max(start_s + 0.2, float(end_s or 0.0))
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return {"ok": False, "error": "无法打开源视频"}
    tmp_path = ""
    writer = None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        start_frame = max(0, int(start_s * fps))
        end_frame = int(end_s * fps)
        if total > 0:
            end_frame = min(total, end_frame)
        if end_frame <= start_frame:
            return {"ok": False, "error": "时间段为空"}
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        fd, tmp_path = tempfile.mkstemp(prefix="scope_clip_", suffix=".mp4")
        os.close(fd)
        writer = cv2.VideoWriter(
            tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            return {"ok": False, "error": "无法创建 mp4（缺少 mp4v 编码器）"}
        count = end_frame - start_frame
        for i in range(count):
            if ctx is not None and ctx.cancelled():
                return {"ok": False, "error": "已取消"}
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            if i % max(1, count // 100) == 0 and ctx is not None:
                ctx.progress((i + 1) / count * 100.0,
                             f"导出片段 {i + 1}/{count}")
        writer.release()
        writer = None
        target_path = Path(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(tmp_path, target_path)
        tmp_path = ""
        return {"ok": True, "path": str(target_path), "frames": count,
                "fps": fps, "size": [width, height]}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        try:
            cap.release()
        except Exception:
            pass
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass
        if tmp_path and Path(tmp_path).exists():
            try:
                Path(tmp_path).unlink()
            except OSError:
                pass

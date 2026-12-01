"""双文件源多视角逐件录像冒烟：验证每路一个 mp4 + videos 摘要字段。"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication

from scope.config import ConfigStore
from app.services.engine import DetectEngine
from app.services.records import RecordStore


def build_station(store, video):
    from scope.config import CameraConfig
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    if calib.view("CAM2") is None:
        calib.add_view("CAM2", "侧视", copy_from="CAM1")
    base = station.camera
    station.cameras = [
        CameraConfig(id="CAM1", name="俯视", role="primary", source="file",
                     fallback_file=video, width=base.width, height=base.height,
                     fps=base.fps),
        CameraConfig(id="CAM2", name="侧视", role="detail", source="file",
                     fallback_file=video, width=base.width, height=base.height,
                     fps=base.fps),
    ]
    station.sync_primary_camera()
    if recipe.steps:
        recipe.steps[0].views = ["CAM1", "CAM2"]
        recipe.steps[0].fusion = "any"
    return station, recipe, calib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="参考视频.mp4")
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()
    video = str((ROOT / args.video) if not Path(args.video).is_absolute()
                else Path(args.video))
    app = QCoreApplication(sys.argv[:1])
    store = ConfigStore(ROOT / "config")
    station, recipe, calib = build_station(store, video)
    clip_root = Path(tempfile.mkdtemp(prefix="scope_multi_clip_"))
    app_cfg = {
        "output": {"record": False, "dir": str(clip_root / "session"),
                   "clip": {"enabled": True, "policy": "all", "view": "raw",
                            "scale": 0.5, "fps": 10.0, "post_roll_s": 0.5,
                            "max_clip_s": 60.0, "min_free_gb": 0.0}},
        "cycle": {"mode": "manual"},
    }
    eng = DetectEngine(station, recipe, calib, app_cfg, clip_root=clip_root)
    eng.start()
    time.sleep(args.seconds)
    eng.stop()
    stopped = eng.wait(10000)
    time.sleep(1.0)
    print("stopped", stopped, "finished", eng.isFinished())
    states = dict(eng._clip_states)
    print("states", {k: (v.get("file"), v.get("status")) for k, v in states.items()})
    if len(states) < 2:
        print("FAIL: expected 2 view clips, got", len(states))
        return 2
    files = [clip_root / str(v.get("file") or "") for v in states.values()]
    for f in files:
        print("file", f, f.is_file(), f.stat().st_size if f.is_file() else 0)
    if not all(f.is_file() and f.stat().st_size > 0 for f in files):
        print("FAIL: clip files missing/empty")
        return 3
    # 用引擎的 summary 字段验证 RecordStore 能存 videos / 导出导入
    rstore = RecordStore(clip_root)
    summary = {
        "id": "20261109-120000-ST01-test",
        "station_id": "ST01", "result": "partial",
        "video_file": str(states["CAM1"].get("file") or ""),
        "video_status": "recording",
        "videos": [{"camera_id": k, "name": k,
                    "file": str(v.get("file") or ""),
                    "status": "recording", "start_s": 0.0, "end_s": 1.0}
                   for k, v in states.items()],
        "steps": [], "alarms": [], "signals": [],
    }
    entry = rstore.append(summary)
    files_out = rstore.record_files(entry["id"])
    print("record videos", [(v["camera_id"], v["file"].name,
                             v["file"].is_file())
                            for v in files_out["videos"]])
    if len(files_out["videos"]) != 2:
        print("FAIL: RecordStore videos count")
        return 4
    rstore.update_record_video(entry["id"], "CAM2",
                               {"video_status": "saved", "video_end_s": 2.0})
    data = rstore.get(entry["id"]) or {}
    print("updated", [(v.get("camera_id"), v.get("video_status"))
                      for v in data.get("videos", [])])
    bundle = clip_root / "bundle.zip"
    exported = rstore.export_bundle([entry], bundle)
    print("export", exported)
    imp_root = Path(tempfile.mkdtemp(prefix="scope_import_rec_")) / "records"
    imp = RecordStore(imp_root)
    imported = imp.import_bundle(bundle, policy="new")
    print("import", imported)
    rows = imp.list_records()
    if not rows:
        print("FAIL: imported rows empty")
        return 5
    rid2 = str(rows[0].get("id") or "")
    files2 = imp.record_files(rid2)
    print("imported videos", [(v["camera_id"], v["file"].name,
                               v["file"].is_file())
                              for v in files2["videos"]])
    if len(files2["videos"]) != 2 or not all(v["file"].is_file()
                                             for v in files2["videos"]):
        print("FAIL: imported videos")
        return 6
    print("smoke_multi_records OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

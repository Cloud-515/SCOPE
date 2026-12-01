#!/usr/bin/env python
"""逐件录像 + 完整数据包回归自检（不启动界面）。

    python tools/smoke_clip.py

检查：编码器可用、mp4/旁车落盘、记录导入导出、索引重建。
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scope.recording import ClipConfig, ClipRecorder          # noqa: E402
from SCOPE_App.app.services.records import RecordStore       # noqa: E402


def main() -> int:
    base = Path(tempfile.mkdtemp(prefix="scope_smoke_clip_"))
    records = base / "records"
    rid = "20261103-120000-ST01-smoke"
    video_rel = f"20261103/{rid}.mp4"
    cfg = ClipConfig(enabled=True, scale=0.5, fps=15, post_roll_s=0)
    events: list[dict] = []
    rec = ClipRecorder(cfg, on_event=events.append)
    rec.open(rid, records / video_rel, 0.0, 15.0, (640, 360))
    for i in range(30):
        frame = np.full((360, 640, 3), (i * 8) % 255, np.uint8)
        rec.submit(rid, frame, i / 15.0)
        time.sleep(0.01)                       # 模拟真实帧间隔，避免队列背压
    rec.close(rid, keep=True)
    rec.shutdown()
    time.sleep(0.3)

    video = records / video_rel
    side = video.with_suffix(".video.json")
    assert video.is_file() and video.stat().st_size > 0, "mp4 未生成"
    meta = json.loads(side.read_text(encoding="utf-8"))
    assert meta.get("status") == "saved", meta
    assert int(meta.get("frames") or 0) >= 20, meta

    store = RecordStore(records)
    store.append({
        "id": rid, "created_at": "2026-11-03T12:00:00+08:00",
        "station_id": "ST01", "result": "ok",
        "video_file": video_rel, "video_start_s": 0.0,
        "video_end_s": 2.0, "video_status": "saved",
        "steps": [{"id": "s1", "name": "步骤1", "status": "ok"}],
    }, [{"t": 0.0, "cycle_t": 0.0}])
    rows = store.list_records(limit=0)
    assert len(rows) == 1, rows
    bundle = base / "bundle.zip"
    exported = store.export_bundle(rows, bundle, True,
                                   {"date_from": "2026-11-03"})
    assert exported.get("ok"), exported
    assert exported.get("records") == 1 and exported.get("videos") == 1, exported

    imported = RecordStore(base / "imported")
    result = imported.import_bundles([bundle, bundle], "skip")
    assert result.get("ok"), result
    assert result.get("imported") == 1 and result.get("skipped") == 1, result
    data = imported.get(rid)
    assert data and (imported.root / data["video_file"]).is_file(), data
    assert imported.signals(rid), "信号 CSV 未导入"

    print(f"PASS 逐件录像与数据包回归（编码器 {meta.get('encoder')}，"
          f"{video.stat().st_size} bytes，包 {bundle.stat().st_size} bytes）")
    print(f"     临时目录：{base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

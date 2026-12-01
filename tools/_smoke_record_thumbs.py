"""一次性冒烟：记录落盘 -> ZIP 导出 -> 导入 -> 删除，缩略图全程跟随。"""
from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))

from app.services.records import RecordStore  # noqa: E402
from scope.thumbs import save_jpeg  # noqa: E402


def main() -> int:
    base = ROOT / "out" / "缩略图测试"
    shutil.rmtree(base, ignore_errors=True)
    root1 = base / "rec1"
    root2 = base / "rec2"
    store = RecordStore(root1)
    rid = "20261201-091500-ST01-test"
    day = rid[:8]
    img = np.zeros((80, 120, 3), np.uint8)
    img[:] = (40, 180, 220)
    thumb_rel = f"{day}/{rid}.thumbs/s1.jpg"
    assert save_jpeg(root1 / thumb_rel, img, 160, 80)
    summary = {
        "id": rid, "created_at": "2026-12-01T09:15:00+08:00",
        "station_id": "ST01", "recipe_id": "RP01",
        "calibration_id": "CL01", "result": "ok",
        "steps": [{"id": "s1", "name": "四角", "status": "ok",
                   "thumb": thumb_rel, "thumb_t": 14.399,
                   "thumb_kind": "ok", "thumb_fallback": "roi"}],
        "required_done": 1, "required_total": 1,
        "steps_done": 1, "steps_total": 1, "cycle_time_s": 20.0,
    }
    entry = store.append(summary)
    assert entry.get("detail"), entry
    stats = store.storage_stats()
    print("stats", stats)
    assert stats.get("thumbs") == 1, stats

    bundle = base / "bundle.zip"
    result = store.export_bundle([entry], bundle)
    print("export", result)
    assert result.get("ok"), result
    assert result.get("files") == 2, result

    store2 = RecordStore(root2)
    imported = store2.import_bundle(bundle, policy="new")
    print("import", imported)
    assert imported.get("ok") and imported.get("imported") == 1, imported
    rows = store2.list_records()
    assert len(rows) == 1, rows
    new_id = rows[0]["id"]
    data = store2.get(new_id) or {}
    thumb = str((data.get("steps") or [{}])[0].get("thumb") or "")
    print("new id", new_id, "thumb", thumb)
    assert thumb.endswith(".thumbs/s1.jpg"), thumb
    assert (root2 / thumb).is_file(), thumb

    removed = store2._remove_row_files(rows[0])
    print("removed bytes", removed)
    assert not (root2 / thumb).exists(), "缩略图未删除"
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

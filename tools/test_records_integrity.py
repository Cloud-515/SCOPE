"""记录完整性/导入安全回归（临时目录，不碰真实 data/）。"""
from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))

from app.services.records import (RecordStore, _safe_camera_id,  # noqa: E402
                                  _safe_record_id)


def temp_store(name: str) -> RecordStore:
    root = ROOT / "out" / name
    if root.exists():
        for p in sorted(root.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            else:
                p.rmdir()
    return RecordStore(root)


def add_record(store: RecordStore, rid: str, video_text: str = "OLD") -> Path:
    store.append({
        "id": rid,
        "created_at": "2026-11-11T10:00:00+08:00",
        "result": "ok", "cycle_time_s": 1.0,
        "video_file": f"20261111/{rid}.mp4",
        "videos": [{"camera_id": "CAM1", "file": f"20261111/{rid}.mp4"}],
    }, [])
    path = store.root / "20261111" / f"{rid}.mp4"
    path.write_bytes(video_text.encode("utf-8"))
    return path


def test_ensure_index() -> None:
    store = temp_store("_integrity_index")
    rid1 = "20261111-100001-ST01-a001"
    rid2 = "20261111-100002-ST01-a002"
    add_record(store, rid1)
    add_record(store, rid2)
    assert len(store.list_records(limit=0)) == 2

    store.index_path.write_text("", encoding="utf-8")
    fresh = RecordStore(store.root)
    assert fresh.ensure_index() is True
    assert fresh.index_path.stat().st_size > 0
    assert len(fresh.list_records(limit=0)) == 2

    rid3 = "20261111-100003-ST01-a003"
    add_record(fresh, rid3)
    assert len(fresh.list_records(limit=0)) == 3, fresh.list_records(limit=0)

    lines = fresh.index_path.read_text(encoding="utf-8").splitlines()
    fresh.index_path.write_text("\n".join(lines[:1]) + "\n", encoding="utf-8")
    partial = RecordStore(store.root)
    assert partial.ensure_index() is True
    assert len(partial.list_records(limit=0)) == 3
    print("  ensure_index empty/partial OK")


def test_cleanup_orphans_multiview() -> None:
    store = temp_store("_integrity_cleanup")
    rid = "20261111-100000-ST01-b001"
    folder = store.root / "20261111"
    folder.mkdir(parents=True, exist_ok=True)
    files = [f"{rid}.json", f"{rid}.mp4", f"{rid}.CAM2.mp4",
             f"{rid}.video.json", f"{rid}.CAM2.video.json"]
    old = time.time() - 3600
    for name in files:
        path = folder / name
        path.write_text("{}", encoding="utf-8")
        os.utime(path, (old, old))
    result = store.cleanup_orphans(min_age_s=0)
    assert result["removed"] == 0, result
    for name in files:
        assert (folder / name).is_file(), name
    print("  cleanup_orphans keeps secondary view OK")


def test_safe_ids() -> None:
    assert _safe_record_id("20261111-100000-ST01-abcd")
    for bad in ("", ".", "..", "../x", "..\\x", "C:evil", "/abs", "x/y"):
        assert _safe_record_id(bad) == "", bad
    assert _safe_camera_id("CAM2")
    for bad in ("", ".", "..", "../x", "..\\x", "C:evil", "CON"):
        assert _safe_camera_id(bad) == "", bad

    store = temp_store("_integrity_members")
    rid = "20261111-100000-ST01-c001"
    names = {
        f"videos/{rid}.mp4",
        f"videos/{rid}.CAM2.mp4",
        f"videos/{rid}.../evil.mp4",
    }
    errors = []
    members = store._video_members(names, rid, errors)
    cams = [m[0] for m in members]
    assert cams == ["CAM1", "CAM2"], (cams, errors)
    assert errors, errors
    print("  safe id / video member filtering OK")


def test_overwrite_rollback() -> None:
    store = temp_store("_integrity_overwrite")
    rid = "20261111-100000-ST01-d001"
    old_video = add_record(store, rid, "OLD")
    old_detail = store.detail_path(rid)
    assert old_detail is not None
    old_bytes = old_detail.read_bytes()

    bundle = store.root.parent / "_integrity_bundle.zip"
    new_data = {"id": rid, "created_at": "2026-11-11T11:00:00+08:00",
                "result": "ok", "cycle_time_s": 2.0}
    with zipfile.ZipFile(bundle, "w") as zf:
        zf.writestr(f"records/{rid}.json",
                    json.dumps(new_data, ensure_ascii=False))
        zf.writestr(f"videos/{rid}.mp4", b"NEW")

    def fail_json(path, data):
        raise OSError("disk full")

    store._atomic_json = fail_json
    try:
        result = store.import_bundle(bundle, policy="overwrite")
    finally:
        del store._atomic_json
        bundle.unlink(missing_ok=True)
    assert result["imported"] == 0, result
    assert any("已恢复旧记录" in e for e in result["errors"]), result
    assert old_detail.read_bytes() == old_bytes, "old detail not restored"
    assert old_video.read_bytes() == b"OLD", "old video not restored"
    assert len(store.list_records(limit=0)) == 1
    print("  overwrite failure restores old record OK")


def main() -> int:
    test_ensure_index()
    test_cleanup_orphans_multiview()
    test_safe_ids()
    test_overwrite_rollback()
    print("test_records_integrity OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

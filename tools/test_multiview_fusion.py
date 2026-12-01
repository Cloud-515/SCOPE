"""多视角 item 融合纯函数单测（不需要相机/OpenCV 检测）。"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.multiview import (ItemEvidence, ViewStepEvidence, assigned_views,  # noqa: E402
                             fuse_step, item_key, items_from_corner_states,
                             items_from_dust_items, items_from_ring_states)


def make_step(fusion="primary", mode="count_changed", need=4, quorum=1,
              views=None):
    return SimpleNamespace(
        fusion=fusion,
        complete=SimpleNamespace(mode=mode, need=need),
        quorum=quorum,
        views=list(views or []),
    )


def ev(view_id, keys_done, keys_all=None, valid=True, progress=None,
       done=None):
    keys_all = list(keys_all if keys_all is not None else keys_done)
    items = {}
    for key in keys_all:
        d = key in set(keys_done)
        items[key] = ItemEvidence(key=key, done=d, progress=1.0 if d else 0.0)
    if progress is None:
        progress = (sum(1 for x in items.values() if x.done) / len(items)
                    if items else 0.0)
    if done is None:
        done = bool(items) and all(x.done for x in items.values())
    return ViewStepEvidence(view_id=view_id, progress=progress, done=done,
                            items=items, valid=valid)


def corners(prefix="corners:"):
    return [prefix + n for n in ("左上螺丝", "右上螺丝", "左下螺丝", "右下螺丝")]


def rings(n=52):
    keys = []
    for r in range(4):
        for c in range(13):
            keys.append(item_key("weld_rings", f"R{r}C{c}"))
    return keys[:n]


TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


@test
def test_corners_split_union():
    keys = corners()
    a = ev("CAM1", keys[:2], keys[:2])
    b = ev("CAM2", keys[2:], keys[2:])
    f = fuse_step(make_step("items_any", "count_changed", 4), [a, b],
                  ["CAM1", "CAM2"])
    assert f.done, f
    assert abs(f.progress - 1.0) < 1e-9, f.progress
    assert len(f.items) == 4, f.items
    assert "并集 4/4" in f.detail, f.detail


@test
def test_weld_split_ratio():
    keys = rings(52)
    a = ev("CAM1", keys[:24], keys[:26])
    b = ev("CAM2", keys[26:49], keys[26:])
    f = fuse_step(make_step("items_any", "ratio", 0.9), [a, b],
                  ["CAM1", "CAM2"])
    assert len(f.items) == 52, len(f.items)
    assert abs(f.progress - 47 / 52) < 1e-6, f.progress
    assert f.done, f


@test
def test_overlap_not_double_counted():
    keys = rings(52)
    a = ev("CAM1", keys[:47], keys)
    b = ev("CAM2", keys[:47], keys)
    f = fuse_step(make_step("items_any", "ratio", 0.9), [a, b],
                  ["CAM1", "CAM2"])
    assert len(f.items) == 52, len(f.items)
    assert abs(f.progress - 47 / 52) < 1e-6, f.progress
    assert f.done


@test
def test_items_all_intersection():
    k_shared = item_key("corners", "左上螺丝")
    k_only_a = item_key("corners", "右上螺丝")
    a = ev("CAM1", [k_shared, k_only_a], [k_shared, k_only_a])
    k_only_b = item_key("corners", "左下螺丝")
    b = ev("CAM2", [k_only_b], [k_shared, k_only_b])
    f = fuse_step(make_step("items_all", "count_changed", 1), [a, b],
                  ["CAM1", "CAM2"])
    assert not f.items[k_shared].done, "shared item must require both views"
    assert f.items[k_only_a].done, "item seen by one view follows that view"
    assert f.done, f


@test
def test_items_all_invalid_blocks():
    keys = rings(4)
    a = ev("CAM1", keys, keys)
    b = ev("CAM2", keys, keys, valid=False)
    f = fuse_step(make_step("items_all", "ratio", 0.9), [a, b],
                  ["CAM1", "CAM2"])
    assert not f.done, "invalid assigned view must block items_all"
    assert "视角失效" in f.detail, f.detail


@test
def test_step_level_any_all_quorum():
    keys = corners()
    a = ev("CAM1", keys[:2], keys, progress=0.4, done=False)
    b = ev("CAM2", keys, keys, progress=0.9, done=True)
    any_f = fuse_step(make_step("any"), [a, b], ["CAM1", "CAM2"])
    assert any_f.done and abs(any_f.progress - 0.9) < 1e-9, any_f
    assert any_f.source == "CAM2", any_f.source
    all_f = fuse_step(make_step("all"), [a, b], ["CAM1", "CAM2"])
    assert not all_f.done and abs(all_f.progress - 0.4) < 1e-9, all_f
    quorum_f = fuse_step(make_step("quorum", quorum=1), [a, b],
                         ["CAM1", "CAM2"])
    assert quorum_f.done, quorum_f


@test
def test_primary_does_not_switch():
    keys = corners()
    a = ev("CAM1", [], keys, valid=False, progress=0.0, done=False)
    b = ev("CAM2", keys, keys, progress=1.0, done=True)
    f = fuse_step(make_step("primary"), [a, b], ["CAM1", "CAM2"])
    assert not f.done, "primary must not silently switch to CAM2"
    assert "主视角" in f.detail, f.detail


@test
def test_items_any_invalid_view_items_not_counted():
    keys = corners()
    a = ev("CAM1", keys[:2], keys[:2], progress=1.0, done=True)
    b = ev("CAM2", keys[2:], keys[2:], valid=False, progress=1.0, done=True)
    f = fuse_step(make_step("items_any", "count_changed", 4), [a, b],
                  ["CAM1", "CAM2"])
    assert not f.done, "stale/invalid view evidence must not complete items"
    assert "并集 2/4" in f.detail, f.detail
    assert "视角失效" in f.detail, f.detail


@test
def test_item_extractors():
    corner_states = [
        SimpleNamespace(name="左上螺丝", done=True, state="已拆"),
        SimpleNamespace(name="右上螺丝", done=False, state="有螺丝"),
    ]
    ci = items_from_corner_states(corner_states)
    assert ci["corners:左上螺丝"].done
    assert not ci["corners:右上螺丝"].done

    ring_states = [
        SimpleNamespace(row=0, col=0, marked=True, state="marked",
                        line_ratio=0.5),
        SimpleNamespace(row=0, col=1, marked=False, state="idle",
                        line_ratio=0.0),
    ]
    ri = items_from_ring_states(ring_states)
    assert ri["weld_rings:R0C0"].done
    assert not ri["weld_rings:R0C1"].done
    assert abs(ri["weld_rings:R0C0"].meta["line_ratio"] - 0.5) < 1e-9

    di = items_from_dust_items([
        {"label": "R0C0", "passed": True, "coverage": 0.9},
        {"label": "R0C1", "done": False, "progress": 0.2},
    ], group="weld_rings")
    assert di["weld_rings:R0C0"].done
    assert abs(di["weld_rings:R0C1"].progress - 0.2) < 1e-9
    zi = items_from_dust_items([{"name": "R0C0", "done": True}],
                               group="vacuum_surface", zone=True)
    assert "vacuum_surface:ZR0C0" in zi


@test
def test_assigned_views_default_primary():
    assert assigned_views(SimpleNamespace(views=[]), "CAM1") == ["CAM1"]
    assert assigned_views(SimpleNamespace(views=["CAM2", "CAM1"]), "CAM1") == [
        "CAM2", "CAM1"]


def main():
    ok = 0
    for fn in TESTS:
        try:
            fn()
        except AssertionError as exc:
            print(f"  FAIL {fn.__name__}: {exc}")
        except Exception as exc:                       # noqa: BLE001
            print(f"  ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"  OK  {fn.__name__}")
            ok += 1
    print(f"\n{ok}/{len(TESTS)} 通过")
    return 0 if ok == len(TESTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())

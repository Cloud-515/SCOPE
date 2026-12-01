#!/usr/bin/env python
"""黄金集对拍：比较两份 baseline/candidate JSONL，输出一致率与差异区间。

用法：
    python tools/golden_compare.py --case-dir tests/golden/ref_full \
        --candidate tests/golden/ref_full/baseline.jsonl

判定口径：
* 硬字段：current / finished / 工步 status / done / late / tolerated / forced /
  manual / 角位与长边完成位 / 贴纸位 / 焊环标记位 / 吸尘环计数 —— 必须完全一致。
* 软字段：工步 progress、吸尘覆盖率 —— 允许容差（默认 0.02）。
* 迁移：每个工步首次 done 的帧号允许 ±N 帧（默认 1 帧）。
* 任一硬字段不一致或迁移超差 -> fail（退出码 1）。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

HARD_STEP_KEYS = ("status", "done", "late", "tolerated", "forced", "manual")
SOFT_STEP_KEYS = ("progress",)
HARD_ITEM_KEYS = ("corners_done", "edges_done", "sticker_done",
                  "sticker_present", "rings", "ring_state",
                  "vac_passed", "vac_valid")
SOFT_ITEM_KEYS = ("vac_cov",)


def _load_jsonl(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno} JSON 解析失败：{exc}")
            frame = int(row.get("frame", -1))
            if frame < 0:
                raise SystemExit(f"{path}:{lineno} 缺少 frame")
            rows[frame] = row
    return rows


def _flatten(row: dict) -> dict[str, Any]:
    out: dict[str, Any] = {
        "current": str(row.get("current", "") or ""),
        "finished": bool(row.get("finished", False)),
    }
    for sid, stat in (row.get("steps") or {}).items():
        for key in HARD_STEP_KEYS + SOFT_STEP_KEYS:
            if key in stat:
                out[f"steps.{sid}.{key}"] = stat[key]
    for key in HARD_ITEM_KEYS + SOFT_ITEM_KEYS:
        items = row.get("items") or {}
        if key in items:
            out[f"items.{key}"] = items[key]
    return out


def _num(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _is_soft(field: str) -> bool:
    return field.endswith(".progress") or field in {"items.vac_cov"}


def _tol_for(field: str, args) -> float:
    if field.endswith(".progress"):
        return float(args.tol_progress)
    if field == "items.vac_cov":
        return float(args.tol_vac)
    return 0.0


def _first_true(rows: dict[int, dict], sid: str, key: str = "done") -> int | None:
    for frame in sorted(rows):
        stat = (rows[frame].get("steps") or {}).get(sid) or {}
        if bool(stat.get(key, False)):
            return frame
    return None


def _first_status(rows: dict[int, dict], sid: str, status: str) -> int | None:
    for frame in sorted(rows):
        stat = (rows[frame].get("steps") or {}).get(sid) or {}
        if str(stat.get("status", "")) == status:
            return frame
    return None


def _merge_divergences(frame_diffs: dict[int, list[str]], gap: int) -> list[dict]:
    intervals: list[dict] = []
    for frame in sorted(frame_diffs):
        fields = frame_diffs[frame]
        if intervals and frame - intervals[-1]["end"] <= gap:
            item = intervals[-1]
            item["end"] = frame
            item["frames"] += 1
            item["fields"] = sorted(set(item["fields"]) | set(fields))
        else:
            intervals.append({"start": frame, "end": frame, "frames": 1,
                              "fields": sorted(set(fields))})
    return intervals


def _value_at(row: dict | None, field: str) -> Any:
    if row is None:
        return None
    flat = _flatten(row)
    return flat.get(field)


def _fmt_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case-dir", default="", help="tests/golden/<case>")
    ap.add_argument("--baseline", default="", help="基线 JSONL；默认 case-dir/baseline.jsonl")
    ap.add_argument("--candidate", required=True, help="待比较的 JSONL")
    ap.add_argument("--out", default="", help="报告目录；默认 case-dir/reports/<时间戳>")
    ap.add_argument("--tol-progress", type=float, default=0.02)
    ap.add_argument("--tol-vac", type=float, default=0.02)
    ap.add_argument("--tol-frames", type=int, default=1,
                    help="工步首次 done 的允许帧差")
    ap.add_argument("--gap", type=int, default=5,
                    help="差异区间合并的最大间隔帧数")
    ap.add_argument("--allow-missing", action="store_true",
                    help="允许两份文件帧集合不一致（默认不允许）")
    args = ap.parse_args()

    case_dir = Path(args.case_dir) if args.case_dir else None
    baseline_path = (Path(args.baseline) if args.baseline else
                     (case_dir / "baseline.jsonl" if case_dir else None))
    if baseline_path is None or not baseline_path.is_file():
        print("找不到基线 JSONL：请传 --baseline 或 --case-dir", file=sys.stderr)
        return 2
    candidate_path = Path(args.candidate)
    if not candidate_path.is_file():
        print(f"找不到 candidate：{candidate_path}", file=sys.stderr)
        return 2

    baseline = _load_jsonl(baseline_path)
    candidate = _load_jsonl(candidate_path)
    if not baseline or not candidate:
        print("基线或 candidate 为空", file=sys.stderr)
        return 2

    common = sorted(set(baseline) & set(candidate))
    missing_base = sorted(set(candidate) - set(baseline))
    missing_cand = sorted(set(baseline) - set(candidate))
    if (missing_base or missing_cand) and not args.allow_missing:
        print(f"帧集合不一致：candidate 多 {len(missing_base)} 帧，"
              f"少 {len(missing_cand)} 帧；加 --allow-missing 才继续",
              file=sys.stderr)
        return 2

    frame_diffs: dict[int, list[str]] = {}
    field_total: dict[str, int] = {}
    field_bad: dict[str, int] = {}
    max_soft: dict[str, float] = {}

    for frame in common:
        fb = _flatten(baseline[frame])
        fc = _flatten(candidate[frame])
        diffs: list[str] = []
        for field in sorted(set(fb) | set(fc)):
            field_total[field] = field_total.get(field, 0) + 1
            vb, vc = fb.get(field), fc.get(field)
            if _is_soft(field):
                delta = abs(_num(vb) - _num(vc))
                max_soft[field] = max(max_soft.get(field, 0.0), delta)
                if delta > _tol_for(field, args):
                    diffs.append(field)
                    field_bad[field] = field_bad.get(field, 0) + 1
            elif vb != vc:
                diffs.append(field)
                field_bad[field] = field_bad.get(field, 0) + 1
        if diffs:
            frame_diffs[frame] = diffs

    # 工步迁移：首次 done / 首次 ok / 首次 ng
    step_ids = sorted({sid for row in baseline.values()
                       for sid in (row.get("steps") or {})})
    transitions: list[dict] = []
    for sid in step_ids:
        for label, fn in (("done", lambda rows: _first_true(rows, sid)),
                          ("ok", lambda rows: _first_status(rows, sid, "ok")),
                          ("ng", lambda rows: _first_status(rows, sid, "ng"))):
            fb, fc = fn(baseline), fn(candidate)
            if fb is None and fc is None:
                continue
            delta = None if (fb is None or fc is None) else int(fc - fb)
            transitions.append({"step": sid, "event": label,
                                "baseline": fb, "candidate": fc,
                                "delta": delta,
                                "ok": (delta is not None
                                       and abs(delta) <= int(args.tol_frames))})
    transition_bad = [t for t in transitions if not t["ok"]]

    intervals = _merge_divergences(frame_diffs, max(0, int(args.gap)))
    hard_bad = sum(n for field, n in field_bad.items() if not _is_soft(field))
    soft_bad = sum(n for field, n in field_bad.items() if _is_soft(field))
    passed = (hard_bad == 0 and soft_bad == 0 and not transition_bad
              and (args.allow_missing or (not missing_base and not missing_cand)))

    summary = {
        "frames_compared": len(common),
        "frames_total_baseline": len(baseline),
        "frames_total_candidate": len(candidate),
        "missing_in_baseline": missing_base[:20],
        "missing_in_candidate": missing_cand[:20],
        "diff_frames": len(frame_diffs),
        "hard_mismatches": hard_bad,
        "soft_mismatches": soft_bad,
        "transition_bad": len(transition_bad),
        "pass": bool(passed),
    }

    out_dir = (Path(args.out) if args.out else
               ((case_dir / "reports" / datetime.now().strftime("%Y%m%d-%H%M%S"))
                if case_dir else Path("golden_reports") /
                datetime.now().strftime("%Y%m%d-%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "format": "scope.golden.compare",
        "version": 1,
        "baseline": str(baseline_path.resolve()),
        "candidate": str(candidate_path.resolve()),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "options": {
            "tol_progress": args.tol_progress,
            "tol_vac": args.tol_vac,
            "tol_frames": args.tol_frames,
            "gap": args.gap,
        },
        "summary": summary,
        "fields": [
            {"field": field, "total": field_total[field],
             "bad": field_bad.get(field, 0),
             "agreement": round(1.0 - field_bad.get(field, 0) / max(1, field_total[field]), 6),
             "max_abs_delta": (round(max_soft.get(field, 0.0), 6)
                               if field in max_soft else None)}
            for field in sorted(field_total)
        ],
        "transitions": transitions,
        "divergences": [
            {"start": item["start"], "end": item["end"],
             "frames": item["frames"], "fields": item["fields"],
             "baseline": {f: _fmt_value(_value_at(baseline.get(item["start"]), f))
                          for f in item["fields"][:8]},
             "candidate": {f: _fmt_value(_value_at(candidate.get(item["start"]), f))
                           for f in item["fields"][:8]}}
            for item in intervals
        ],
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# 黄金集对拍报告：{case_dir.name if case_dir else candidate_path.stem}",
        "",
        f"- 基线：`{baseline_path}`",
        f"- 候选：`{candidate_path}`",
        f"- 比较帧数：{len(common)} / 基线 {len(baseline)} / 候选 {len(candidate)}",
        f"- 结论：**{'PASS' if passed else 'FAIL'}**",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 硬字段不一致 | {hard_bad} |",
        f"| 软字段超差 | {soft_bad} |",
        f"| 迁移超差 | {len(transition_bad)} |",
        f"| 差异帧 | {len(frame_diffs)} |",
        f"| 差异区间 | {len(intervals)} |",
        "",
        "## 字段一致率",
        "",
        "| 字段 | 不一致 / 总数 | 一致率 | 最大软差 |",
        "|---|---|---|---|",
    ]
    for item in report["fields"]:
        if item["bad"] == 0 and item["max_abs_delta"] is None:
            continue
        lines.append(
            f"| `{item['field']}` | {item['bad']} / {item['total']} | "
            f"{item['agreement'] * 100:.2f}% | "
            f"{item['max_abs_delta'] if item['max_abs_delta'] is not None else '—'} |")
    lines += ["", "## 工步迁移", "",
              "| 工步 | 事件 | 基线帧 | 候选帧 | Δ帧 | 判定 |",
              "|---|---|---|---|---|---|"]
    for t in transitions:
        lines.append(
            f"| {t['step']} | {t['event']} | {t['baseline']} | {t['candidate']} | "
            f"{t['delta'] if t['delta'] is not None else '—'} | "
            f"{'ok' if t['ok'] else '**bad**'} |")
    lines += ["", "## 差异区间（最多 20 条）", ""]
    if not intervals:
        lines.append("无差异。")
    else:
        lines += ["| 起止帧 | 帧数 | 字段 | 基线值 | 候选值 |",
                  "|---|---|---|---|---|"]
        for item in report["divergences"][:20]:
            fields = ", ".join(f"`{f}`" for f in item["fields"][:4])
            base = "; ".join(f"{k}={v}" for k, v in list(item["baseline"].items())[:4])
            cand = "; ".join(f"{k}={v}" for k, v in list(item["candidate"].items())[:4])
            lines.append(f"| {item['start']}–{item['end']} | {item['frames']} | "
                         f"{fields} | {base} | {cand} |")
    lines += ["", f"> 报告 JSON：`{out_dir / 'report.json'}`", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"{'PASS' if passed else 'FAIL'} · {len(common)} 帧 · "
          f"硬差异 {hard_bad} · 软超差 {soft_bad} · 迁移超差 {len(transition_bad)}")
    print(f"报告：{out_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

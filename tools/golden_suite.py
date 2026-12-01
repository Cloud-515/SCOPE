#!/usr/bin/env python
"""黄金集套件：按 manifest 逐个重录 + 对拍，输出通过/失败汇总。

用法：
    python tools/golden_suite.py                 # 全部 case，各跑 1 次
    python tools/golden_suite.py --repeat 10     # 确定性检查
    python tools/golden_suite.py --case ref_full # 只跑一个

说明：
* 每个 case 的 manifest.json 记录了视频路径、起始帧、limit、stride；
  视频本身不入库，换机器时需要把视频放到 manifest 里的路径（或改 manifest）。
* 每次运行的 JSONL/报告写到 tests/golden/_runs/<时间戳>/<case>/runN/；
  不覆盖已入库的 baseline.jsonl。
* 退出码：0=全部通过；1=有失败；2=参数/环境错误。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "tools" / "golden_record.py"
COMPARE = ROOT / "tools" / "golden_compare.py"


def _load_cases(names: list[str]) -> list[tuple[Path, dict, Path]]:
    root = ROOT / "tests" / "golden"
    cases: list[tuple[Path, dict, Path]] = []
    if not root.is_dir():
        return cases
    for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if case_dir.name.startswith("_") or case_dir.name.endswith("_rerun"):
            continue
        manifest_path = case_dir / "manifest.json"
        if not manifest_path.is_file():
            continue
        if names and case_dir.name not in names:
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"跳过 {case_dir.name}：manifest 解析失败 {exc}")
            continue
        video = Path(str((manifest.get("video") or {}).get("path") or ""))
        if not video.is_file():
            print(f"跳过 {case_dir.name}：视频不存在 {video}")
            continue
        cases.append((case_dir, manifest, video))
    return cases


def _run(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace")
    return proc.returncode, proc.stdout or ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", action="append", default=[],
                    help="只跑指定 case（可重复）")
    ap.add_argument("--repeat", type=int, default=1,
                    help="每个 case 重复次数（确定性检查）")
    ap.add_argument("--work", default="",
                    help="运行目录；默认 tests/golden/_runs/<时间戳>")
    ap.add_argument("--verbose", action="store_true", help="打印每个 case 的完整输出")
    args = ap.parse_args()

    repeat = max(1, int(args.repeat))
    work = (Path(args.work) if args.work else
            ROOT / "tests" / "golden" / "_runs" /
            datetime.now().strftime("%Y%m%d-%H%M%S"))
    cases = _load_cases(list(args.case))
    if not cases:
        print("没有可运行的 case（检查 tests/golden/*/manifest.json 与视频路径）",
              file=sys.stderr)
        return 2
    work.mkdir(parents=True, exist_ok=True)
    print(f"共 {len(cases)} 个 case × {repeat} 次 -> {work}")

    rows: list[dict] = []
    t_all = time.perf_counter()
    for case_dir, manifest, video in cases:
        case = case_dir.name
        passed = 0
        failed: list[str] = []
        for run_idx in range(1, repeat + 1):
            out = work / case / f"run{run_idx}"
            cmd = [sys.executable, "-I", str(RECORD),
                   "--case", case, "--video", str(video),
                   "--out", str(out), "--overwrite", "--quiet"]
            if int(manifest.get("start_frame") or 0):
                cmd += ["--start", str(int(manifest["start_frame"]))]
            if int(manifest.get("limit") or 0):
                cmd += ["--limit", str(int(manifest["limit"]))]
            if int(manifest.get("stride") or 1) != 1:
                cmd += ["--stride", str(int(manifest["stride"]))]
            rc, output = _run(cmd)
            if rc != 0:
                failed.append(f"run{run_idx}:record(rc={rc})")
                if args.verbose:
                    print(output)
                continue
            cmp_cmd = [sys.executable, "-I", str(COMPARE),
                       "--case-dir", str(case_dir),
                       "--candidate", str(out / "baseline.jsonl"),
                       "--out", str(out / "report")]
            rc, cmp_out = _run(cmp_cmd)
            if rc == 0:
                passed += 1
            else:
                failed.append(f"run{run_idx}:compare(rc={rc})")
                if args.verbose:
                    print(cmp_out)
                else:
                    print(cmp_out.strip().splitlines()[-2:] if cmp_out else "")
        rows.append({"case": case, "runs": repeat, "passed": passed,
                     "failed": failed})
        status = "PASS" if passed == repeat else "FAIL"
        print(f"  {case:18s} {status}  {passed}/{repeat}"
              + (f"  失败: {', '.join(failed)}" if failed else ""))

    elapsed = time.perf_counter() - t_all
    ok = all(row["passed"] == row["runs"] for row in rows)
    summary = {
        "format": "scope.golden.suite",
        "version": 1,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "repeat": repeat,
        "elapsed_s": round(elapsed, 2),
        "pass": ok,
        "cases": rows,
    }
    (work / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{'PASS' if ok else 'FAIL'} · {len(cases)} case × {repeat} · "
          f"{elapsed:.1f}s · {work / 'summary.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

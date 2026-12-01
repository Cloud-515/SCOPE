"""合并 audit 时间与 score 判定，输出每环最终的“划线前/后”表。

before 统一用 30.5s 无墨参考图（每环 ref_<ring>.png）；
after 取点亮后第一个真正看到线的时刻（p05/p2/p5），并给出提前量估计。
"""
from __future__ import annotations

import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "_weld_audit")


def main() -> None:
    rings = {r["ring"]: r for r in csv.DictReader(
        open(os.path.join(OUT, "rings.csv"), encoding="utf-8-sig"))}
    scores = {r["ring"]: r for r in csv.DictReader(
        open(os.path.join(OUT, "score.csv"), encoding="utf-8-sig"))}
    rows = []
    for name, r in rings.items():
        s = scores.get(name, {})
        first = s.get("first", "p05")
        if first not in ("p05", "p2", "p5"):
            first = "p5"
        rows.append({
            "ring": name,
            "before_t": 30.5,
            "before_frame": 915,
            "before_img": f"{name}_ref.png",
            "mark_t": r["mark_t"],
            "mark_frame": r["mark_frame"],
            "after_t": r.get(f"{first}_t", ""),
            "after_frame": int(round(float(r[f"{first}_t"]) * 30.0))
            if r.get(f"{first}_t") else "",
            "after_img": f"{name}_{first}.png",
            "p05_score": s.get("p05", ""),
            "p2_score": s.get("p2", ""),
            "p5_score": s.get("p5", ""),
            "estimated_early_s": s.get("early_s", ""),
        })
    path = os.path.join(OUT, "per_ring_before_after.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", path)
    for r in rows:
        print(f"{r['ring']:6s} before=30.50s/915  mark={r['mark_t']:>6}s  "
              f"after={r['after_t']:>6}s  early~{r['estimated_early_s']}s  "
              f"{r['before_img']} -> {r['after_img']}")


if __name__ == "__main__":
    main()

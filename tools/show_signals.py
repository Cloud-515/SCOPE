"""打印信号 CSV 的紧凑时间线。"""
import csv
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "out/sig_tune.csv"
step = int(sys.argv[2]) if len(sys.argv) > 2 else 20
rows = list(csv.DictReader(open(path, encoding="utf-8")))
print(f"{path}: {len(rows)} 行")
keys = rows[0].keys() if rows else []
extra = "  fg比  吸尘激活" if "fg_ratio" in keys else ""
print("   t    焊环  长边0  长边1  四角  吸尘" + extra)
for r in rows[::step]:
    line = (f"{float(r['t']):7.1f} {r['marked']:>5} {float(r['edge0_cov']):6.2f} "
            f"{float(r['edge1_cov']):6.2f} {r['corners_ok']:>5} {float(r['vacuum_cov']):6.2f}")
    if extra:
        line += f" {float(r['fg_ratio']):6.2f} {r['vac_active']:>7}"
    print(line)

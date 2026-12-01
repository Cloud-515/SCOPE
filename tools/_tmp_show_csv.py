import csv
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "out/screw_diag/corners_probe.csv"
step = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
names = [c[:-6] for c in rows[0].keys() if c.endswith("_ratio")]
print("names:", names)
last = -1e9
for r in rows:
    t = float(r["t"])
    if t - last < step - 1e-6:
        continue
    last = t
    out = [f"t={t:5.2f}"]
    for n in names:
        out.append(f"{n[:2]}:r={float(r[n+'_ratio']):.2f},c={float(r[n+'_contrast']):.2f},"
                   f"m={float(r[n+'_motion']):.2f},s={r[n+'_stable']},"
                   f"{'H' if r[n+'_removed']=='1' else ('S' if r[n+'_present']=='1' else '-')}")
    print(" | ".join(out))

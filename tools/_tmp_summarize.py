import csv

path = "out/screw_diag/corners_after.csv"
rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
names = [c[:-6] for c in rows[0].keys() if c.endswith("_ratio")]
print("rows", len(rows), "names", names)

# 每个角首次判出、以及判出前是否出现过“已拆”误报
for n in names:
    first = None
    flips = 0
    prev = False
    for r in rows:
        cur = r[n + "_removed"] == "1"
        if cur and not prev:
            flips += 1
            if first is None:
                first = float(r["t"])
        prev = cur
    print(f"{n}: first_removed={first} flips={flips}")

# 步进度
keys = [k for k in rows[0].keys() if k.startswith("step_")]
print("step keys:", keys)
for k in keys:
    first_full = None
    for r in rows:
        if float(r[k]) >= 0.999:
            first_full = float(r["t"])
            break
    print(f"{k}: first 100% at {first_full}")

# 打印 0-16s 每 1s 的状态
last = -1.0
for r in rows:
    t = float(r["t"])
    if t - last < 1.0:
        continue
    last = t
    print(f"t={t:5.1f} " + " ".join(
        f"{n[:2]}:{r[n + '_state'] if n + '_state' in r else ('H' if r[n + '_removed'] == '1' else ('S' if r[n + '_present'] == '1' else '-'))}"
        for n in names))

import json

d = json.load(open(r"out/vacuum_head_labels_batch2/candidates.json", encoding="utf-8"))
print(type(d), list(d)[:5] if isinstance(d, dict) else len(d))
items = d.get("candidates", d) if isinstance(d, dict) else d
for c in items:
    if int(c.get("frame_idx", -1)) == 2385:
        print(json.dumps(c, ensure_ascii=False, indent=1))

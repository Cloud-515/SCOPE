import json

d = json.load(open("config/calib/CL01.json", encoding="utf-8"))
rings = d["groups"][3]["rois"]
syn = [r["name"] for r in rings if r.get("extra", {}).get("synthesized")]
print("synthesized", len(syn), syn)
print("total", len(rings))

import json

def g(p):
    d = json.load(open(p, encoding="utf-8-sig"))
    return [x for x in d["steps"] if x["id"] == "s4"][0]

a, b = g("config/recipes/RP01.json.bak"), g("config/recipes/RP01.json")
print("gate old", a["gate"], "new", b["gate"])
pa, pb = a["params"], b["params"]
for k in sorted(set(pa) | set(pb)):
    if pa.get(k) != pb.get(k):
        print(k, pa.get(k), "->", pb.get(k))

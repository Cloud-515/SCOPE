import json


def dump_edges(path):
    print("==", path)
    d = json.load(open(path, encoding="utf-8"))
    if "roi_long_edges" in d:
        for e in d["roi_long_edges"]:
            print(" ", e.get("name"), e["quad"])
    else:
        for g in d.get("groups", []):
            if g.get("name") == "long_edges":
                for r in g.get("rois", []):
                    print(" ", r.get("name"), r["quad"])


def dump_studio(path):
    print("== studio", path)
    d = json.load(open(path, encoding="utf-8"))
    for g in d["groups"]:
        for r in d["regions"]:
            if r["group"] == g["id"] and ("长边" in r.get("name", "")
                                          or "长边" in g.get("name", "")):
                print(" ", g["id"], g["name"], g["block"], "|", r.get("name"),
                      r["points"])


if __name__ == "__main__":
    for p in ("config/roi.json", "config/calib/CL01.json.bak",
              "config/calib/CL01.json"):
        try:
            dump_edges(p)
        except Exception as exc:  # noqa: BLE001
            print(p, exc)
    dump_studio("config/studio.json")

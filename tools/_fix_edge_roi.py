"""修正近长边 ROI：恢复为沿电池包近侧长边的窄带，并同步 Studio 的长边组。"""
import copy
import json
import shutil

FAR = [[233.2, 315.8], [1613.5, 241.9], [1646.2, 316.2], [204.6, 392.6]]
NEAR = [[76.9, 735.8], [1836.9, 626.2], [1783.4, 540.3], [117.5, 645.6]]


def fix_calib(path):
    shutil.copy2(path, path + ".before_edge_fix")
    d = json.load(open(path, encoding="utf-8"))
    for g in d.get("groups", []):
        if g.get("name") != "long_edges":
            continue
        for r in g.get("rois", []):
            if r.get("name") == "远长边":
                r["quad"] = copy.deepcopy(FAR)
            elif r.get("name") == "近长边":
                r["quad"] = copy.deepcopy(NEAR)
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("calib fixed", path)


def fix_studio(path):
    shutil.copy2(path, path + ".before_edge_fix")
    d = json.load(open(path, encoding="utf-8"))
    for r in d.get("regions", []):
        name = r.get("name", "")
        if "远长边" in name:
            r["points"] = copy.deepcopy(FAR)
        elif "近长边" in name:
            r["points"] = copy.deepcopy(NEAR)
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("studio fixed", path)


if __name__ == "__main__":
    fix_calib("config/calib/CL01.json")
    fix_studio("config/studio.json")

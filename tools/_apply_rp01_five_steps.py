"""把 RP01 对齐成 Studio 的 5 步：贴纸 / 塑料尺 / 焊环 / 吸尘。"""
import copy
import json

P = "config/recipes/RP01.json"
d = json.load(open(P, encoding="utf-8"))
old = {s["id"]: s for s in d["steps"]}

s1 = copy.deepcopy(old["s1"])

s2 = copy.deepcopy(old["s2"])
s2["name"] = "撕两长边贴纸"
s2["action"] = "撕两长边贴纸"
s2["enabled"] = True
s2["required"] = True
s2["detector"] = "edge_sweep"
s2["roi_refs"] = ["long_edges"]
s2["params"] = dict(s2.get("params") or {})
s2["params"]["green_hit"] = 1.0          # 贴纸步骤不靠绿色尺，避免串到下一步
s2["params"]["cover_need"] = 0.5
s2["gate"] = {"mode": "after_progress", "after": "s1", "need": 0.5,
              "fallback_s": 0.0, "on_fallback": "unlock"}
s2["complete"] = {"mode": "coverage", "need": 0.5}
s2["timeout_s"] = 90

s3 = {
    "id": "s3",
    "name": "塑料尺伸两长边",
    "action": "塑料尺伸两长边",
    "phase": "装配",
    "enabled": True,
    "required": True,
    "detector": "edge_checkpoint",
    "roi_refs": ["long_edges"],
    "params": {
        "source": "hand",
        "gates": 10,
        "axis": "auto",
        "band": 0.7,
        "perp_margin": 120,
        "require_order": 1,
        "motion_hot": 0.15,
        "confirm": 2,
        "needs": 0,
    },
    "gate": {"mode": "after_step", "after": "s2", "need": 0.6,
             "fallback_s": 0.0, "on_fallback": "unlock"},
    "complete": {"mode": "ratio", "need": 1.0},
    "tolerance": {"enabled": False, "grace_s": 0.0, "keep_until": "",
                  "on_expire": "continue"},
    "timeout_s": 90,
}

s4 = copy.deepcopy(old["s3"])
s4["id"] = "s4"
s4["gate"] = {"mode": "after_step", "after": "s3", "need": 0.6,
              "fallback_s": 0.0, "on_fallback": "unlock"}
s4["complete"] = {"mode": "ratio", "need": 0.86}
s4["params"] = dict(s4.get("params") or {})
s4["params"]["min_marked_ratio"] = 0.86

s5 = copy.deepcopy(old["s4"])
s5["id"] = "s5"
s5["gate"] = {"mode": "after_step", "after": "s4", "need": 0.6,
              "fallback_s": 0.0, "on_fallback": "unlock"}
s5["complete"] = {"mode": "coverage", "need": 0.85}

d["steps"] = [s1, s2, s3, s4, s5]
json.dump(d, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("ok", [(s["id"], s["name"], s["detector"], s["enabled"], s["required"])
             for s in d["steps"]])

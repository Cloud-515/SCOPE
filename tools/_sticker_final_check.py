# -*- coding: utf-8 -*-
"""最终状态核对。"""
import datetime
import io
import json
import os

ROOT = r"E:\c#code\SCOPE"
p = os.path.join(ROOT, "SCOPE_App", "dist", "SCOPE_App.exe")
st = os.stat(p)
print("exe %.1f MB  修改 %s" % (st.st_size / 1024 / 1024,
                                datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")))

d = json.load(io.open(os.path.join(ROOT, "config", "recipes", "RP01.json"), encoding="utf-8"))
s2 = next(s for s in d["steps"] if s["id"] == "s2")
print("RP01 rev", d["revision"], "| s2:", s2["detector"], "enabled", s2["enabled"],
      s2["roi_refs"], s2["complete"], "static_px", s2["params"]["static_px"])

c = json.load(io.open(os.path.join(ROOT, "config", "calib", "CL01.json"), encoding="utf-8"))
print("CL01 groups", [g["name"] for g in c["groups"]])
gl = {g["name"]: g for g in c["groups"]}
print("CL01 long_sticker == long_edges:",
      gl["long_sticker"]["rois"] == gl["long_edges"]["rois"])
a = gl["long_edges"]["rois"]
b = gl["long_sticker"]["rois"]
print("  keys:", [sorted(r.keys()) for r in a], [sorted(r.keys()) for r in b])
for x, y in zip(a, b):
    print("  %s quad相等=%s" % (x["name"], x["quad"] == y["quad"]))
    print("    long_edges :", x["quad"])
    print("    long_sticker:", y["quad"])

r = json.load(io.open(os.path.join(ROOT, "config", "roi.json"), encoding="utf-8"))
print("roi.json 有 roi_long_sticker:", "roi_long_sticker" in r,
      "| 条数", len(r.get("roi_long_sticker", [])))

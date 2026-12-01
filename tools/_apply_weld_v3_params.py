"""把 v3 焊环参数写进 RP01 s4（通过 ConfigStore 保存，自动留历史快照）。"""
import os
import sys

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
from scope.config.store import ConfigStore  # noqa: E402

store = ConfigStore(os.path.join(ROOT, "config"))
r = store.load_recipe("RP01")
target = next(s for s in r.steps if s.id == "s4")
target.params.update({
    "contact_blob": 0.28,
    "glare_blocks": 0,
    "ink_no_contact": 1,
    "persist_dilate": 1,
    "align_px": 6,
    "bh_delta": 25.0,
    "candidate_fresh_s": 2.0,
    "verify_grace_s": 1.0,
    "ink_lookahead": 6,
    "pad_inside": 0.50,
    "settle_frames": 5,
    "settle_tol": 6.0,
    "max_line_ratio": 1.15,
})
p = store.save_recipe(r)
print("saved", p)
print("revision", r.revision)

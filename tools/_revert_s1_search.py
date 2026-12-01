"""回退 s1 搜索窗参数：80/1.25（探针未跟踪导致的误修）。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scope.config.store import ConfigStore  # noqa: E402

store = ConfigStore(os.path.join(ROOT, "config"))
r = store.load_recipe("RP01")
s1 = next(s for s in r.steps if s.id == "s1")
s1.params["patch_size"] = 80
s1.params["search_expand"] = 1.25
p = store.save_recipe(r)
print("saved", p, "patch", s1.params.get("patch_size"),
      "expand", s1.params.get("search_expand"))

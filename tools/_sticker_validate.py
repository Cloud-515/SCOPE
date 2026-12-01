# -*- coding: utf-8 -*-
"""配方/标定静态校验（recipe.steps 是 StepDef 对象）。"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scope.config.schema import compile_plan, default_params, validate_recipe  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402

store = ConfigStore(os.path.join(ROOT, "config"))
recipe = store.load_recipe("RP01")
calib = store.load_calibration("CL01")

print("标定组:", calib.group_names())
s2 = next(s for s in recipe.steps if s.id == "s2")
missing = set(default_params("edge_sticker")) - set(s2.params)
print("s2 detector=%s enabled=%s required=%s roi=%s" % (s2.detector, s2.enabled,
                                                        s2.required, s2.roi_refs))
print("s2 缺参数:", sorted(missing) or "无")

issues = validate_recipe(recipe, calib)
errs = [i for i in issues if i.level == "error"]
warns = [i for i in issues if i.level == "warn"]
print("错误 %d 条，警告 %d 条" % (len(errs), len(warns)))
for i in errs:
    print("  ", i)
for i in warns:
    print("  ", i)
print("plan:", [(p.id, p.detector, p.complete.mode, p.complete.need, p.enabled)
                for p in compile_plan(recipe)])

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.config.store import ConfigStore
from SCOPE_App.app.services.engine import EnginePipeline

store = ConfigStore("config")
st = store.load_station("ST01")
r = store.load_recipe("RP01")
c = store.load_calibration("CL01")
for s in r.steps:
    if s.id == "s1":
        s.complete.need = 2
    if s.id == "s2":
        s.complete.need = 0.0
    if s.id == "s3":
        s.complete.need = 0.9
e = EnginePipeline(st, r, c)
print("cover_need", e.pipe.edges.cover_need)
print("plan s2", e.pipe.plan[1].complete)
print("s2 params", e.pipe.plan[1].params.get("cover_need"))
print("det params", e.recipe.detector_params().get("edge_sweep"))
print("step ids", [(p.id, p.detector) for p in e.pipe.plan])

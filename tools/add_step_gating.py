"""给 StudioRuntime 加上「只评估当前工步」的门控（含激活时重置）。

意义
----
1. 正确性：前序工序的动作不会污染后续工序（例如工人画线时手里的笔不会被吸尘热力图算进去）；
2. 性能：任一时刻只跑当前工步的检测器，省下其余检测器的开销；
3. 语义：工步激活时重置其内部统计，基线从该工步开始时刻建立。
"""
import ast
import io

P = "scope/studio_core.py"
s = io.open(P, encoding="utf-8").read()

# 1) VisionConfig 增加 strict_eval
s = s.replace(
    """    anchor: dict = field(default_factory=dict)   # {"enabled":bool,"quad":[[x,y]x4],"params":{}}""",
    """    anchor: dict = field(default_factory=dict)   # {"enabled":bool,"quad":[[x,y]x4],"params":{}}
    strict_eval: bool = True     # 只评估"当前工步"的检测器（省算力 + 防串扰）""")

s = s.replace(
    """                "overlay_alpha": self.overlay_alpha, "anchor": self.anchor}""",
    """                "overlay_alpha": self.overlay_alpha, "anchor": self.anchor,
                "strict_eval": self.strict_eval}""")

s = s.replace(
    """                            float(d.get("overlay_alpha", 0.10)),
                            dict(d.get("anchor", {})))""",
    """                            float(d.get("overlay_alpha", 0.10)),
                            dict(d.get("anchor", {})),
                            bool(d.get("strict_eval", True)))""")

# 2) 运行时：门控逻辑
OLD = """        for gid, blk in self.blocks.items():
            blk.update(ctx)
        self.states = {}"""
NEW = """        active_groups = self._active_groups()
        for gid, blk in self.blocks.items():
            if active_groups is not None and gid not in active_groups:
                continue
            blk.update(ctx)
        self.states = {}"""
s = s.replace(OLD, NEW)

# 3) 新增 _active_groups / _reset_group 方法
ANCHOR = """    def step_status(self) -> list:"""
NEW_METHODS = '''    def _active_groups(self) -> set | None:
        """返回当前工步涉及的区域组；None 表示不门控（全部评估）。"""
        if not self.cfg.vision.strict_eval:
            return None
        for st in self.cfg.steps:
            if not st.enabled:
                continue
            ids = [r.id for gid in st.groups for r in self.cfg.regions_of(gid)]
            reached = [self.states.get(i, (False, ""))[0] for i in ids]
            n_ok = sum(1 for v in reached if v)
            ratio = n_ok / max(1, len(ids))
            if st.rule == "count":
                done = n_ok >= st.value
            elif st.rule == "ratio":
                done = ratio >= st.value
            else:
                done = len(ids) > 0 and n_ok == len(ids)
            if not done:
                # 工步切换时重置该工步的积木（基线从本工步开始时刻建立）
                if self._current_step_id != st.id:
                    self._current_step_id = st.id
                    for gid in st.groups:
                        blk = self.blocks.get(gid)
                        if blk is not None:
                            blk.reset()
                return set(st.groups)
        return set()

    def step_status(self) -> list:'''
s = s.replace(ANCHOR, NEW_METHODS, 1)

# 4) __init__ 里初始化 _current_step_id
s = s.replace(
    """        self.anchor = None
        self.points_override: dict = {}""",
    """        self.anchor = None
        self.points_override: dict = {}
        self._current_step_id = None""")

io.open(P, "w", encoding="utf-8").write(s)
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")

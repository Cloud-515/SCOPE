"""按需运行目标定位：只有当前工步的积木真正需要的定位器才执行。

收益：rod_tool / applicator 只在"吸尘"工步才跑，前面几个工步省下约 10 ms/帧。
同时给「涂抹器热力图」积木加上 source 参数，用户可以直接切到 rod_tool。
"""
import ast
import io

# ---------------- 1) Block 基类：声明所需目标 ----------------
P1 = "scope/detector_blocks.py"
s1 = io.open(P1, encoding="utf-8").read()

s1 = s1.replace(
    """    id = "base"
    name = "基础积木"
    desc = "（未实现）"
    params: list = []""",
    """    id = "base"
    name = "基础积木"
    desc = "（未实现）"
    params: list = []
    needs_targets: list = []      # 该积木需要哪些目标定位（供运行时按需执行）""")

# CheckpointBlock：按 source 声明
s1 = s1.replace(
    """    def passed_map(self, region_id: str):
        i = self._idx(region_id)
        return None if i is None else self._passed[i]""",
    """    def passed_map(self, region_id: str):
        i = self._idx(region_id)
        return None if i is None else self._passed[i]

    def targets_needed(self) -> list:
        src = str(self.p["source"])
        return [src] if src in ("hand", "applicator", "rod_tool") else []""")

# ApplicatorHeatBlock：新增 source 参数 + 按需声明
s1 = s1.replace(
    """    params = [
        Param("radius_px", "涂抹半径(像素)", "int", 70, 10, 400, 5,
              help="吸头/棉头的有效作用半径（参考视图像素）"),""",
    """    params = [
        Param("source", "涂抹器来源", "choice", "rod_tool", 0, 0, 0,
              choices=["rod_tool", "applicator", "hand"],
              help="rod_tool=手持棒状工具定位（推荐）；applicator=深色末端；hand=手位置"),
        Param("radius_px", "涂抹半径(像素)", "int", 70, 10, 400, 5,
              help="吸头/棉头的有效作用半径（参考视图像素）"),""")

s1 = s1.replace(
    """    def update(self, ctx: DetectContext) -> None:
        ds = self._ensure_canvas(ctx)
        pts = list(ctx.targets_ref.get("applicator", []))""",
    """    def targets_needed(self) -> list:
        return [str(self.p["source"])]

    def update(self, ctx: DetectContext) -> None:
        ds = self._ensure_canvas(ctx)
        pts = list(ctx.targets_ref.get(str(self.p["source"]), []))""")

io.open(P1, "w", encoding="utf-8").write(s1)

# ---------------- 2) 运行时：只跑需要的定位器 ----------------
P2 = "scope/studio_core.py"
s2 = io.open(P2, encoding="utf-8").read()

s2 = s2.replace(
    """        active_groups = self._active_groups()
        for gid, blk in self.blocks.items():
            if active_groups is not None and gid not in active_groups:
                continue
            blk.update(ctx)""",
    """        active_groups = self._active_groups()
        for gid, blk in self.blocks.items():
            if active_groups is not None and gid not in active_groups:
                continue
            blk.update(ctx)""")

s2 = s2.replace(
    """        # 按依赖顺序执行（如 rod_tool 依赖 hand 的位置）
        order = list(self.targets.keys())""",
    """        # 只执行"当前工步的积木真正需要"的定位器（+ 其依赖），省算力
        need = self._needed_targets()
        if need is not None:
            order = [tid for tid in self.targets if tid in need]
        else:
            order = list(self.targets.keys())""")

ANCHOR = """    def _active_groups(self) -> set | None:"""
NEW = '''    def _needed_targets(self) -> set | None:
        """当前激活积木所需的目标定位集合（含依赖）；None 表示不裁剪。"""
        groups = self._active_groups()
        if groups is None:
            return None
        need = set()
        for gid in groups:
            blk = self.blocks.get(gid)
            if blk is None:
                continue
            fn = getattr(blk, "targets_needed", None)
            if callable(fn):
                need |= set(fn())
            need |= set(getattr(blk, "needs_targets", []) or [])
        # 补上依赖（如 rod_tool 依赖 hand）
        for tid in list(need):
            tp = self.targets.get(tid)
            dep = getattr(tp, "depends", None)
            if dep:
                need.add(dep)
        return need

    def _active_groups(self) -> set | None:'''
s2 = s2.replace(ANCHOR, NEW, 1)

io.open(P2, "w", encoding="utf-8").write(s2)

for p in (P1, P2):
    try:
        ast.parse(io.open(p, encoding="utf-8").read())
        print(f"{p} 语法 OK")
    except SyntaxError as exc:
        print(f"{p} 语法错误 {exc.lineno}: {exc.text}")

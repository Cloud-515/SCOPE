"""工具 profile：把“识别 / 方位 / 接触点”的工具差异集中到 JSON。

一个 profile 描述一把手持工具的有序部件链，例如：

- 吸尘器：``band``（黄胶带握把）→ ``tube``（灰管）→ ``head``（灰嘴）→ ``tip``
- 电批：  ``body``（机体/握把）→ ``chuck``（夹头）→ ``bit``（批头）→ ``tip``

``params`` 直接覆盖检测器参数；``template_profile`` 指向多姿态模板
profile。检测/跟踪/接触点代码不随工具变化，换工具只换 JSON + 模板。

这个文件只负责“读/写/解析”，不依赖 OpenCV。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


def workspace_root() -> Path:
    """优先用 app.runtime 定位工作区根目录；源码运行时回退到项目根。"""
    try:
        from .runtime import workspace_root as _wr
        return Path(_wr())
    except Exception:
        return Path(__file__).resolve().parents[1]


def _resolve(path: str) -> str:
    if not path:
        return ""
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((workspace_root() / p).resolve())


@dataclass
class PartSpec:
    """一个部件的外观/形态约束（当前用于文档与后续通用后端）。"""

    name: str
    role: str = "part"          # anchor / shaft / head / tip
    color_mode: str = "grey"    # band / grey / dark / metal / color
    hsv: tuple = ()             # 色彩模式的使用范围
    area: tuple = (0, 0)
    max_wh: int = 0
    aspect: tuple = (0.0, 0.0)
    note: str = ""


@dataclass
class ToolProfile:
    schema: int = 1
    id: str = "vacuum_01"
    name: str = "吸尘器"
    kind: str = "vacuum"        # vacuum / driver / other
    chain: tuple = ("band", "tube", "head")
    tip_part: str = "head"
    axis_part: str = "tube"
    params: dict = field(default_factory=dict)
    template_profile: str = ""
    work_points: list = field(default_factory=list)
    parts: list = field(default_factory=list)
    note: str = ""

    # ------------------------------------------------------------ 路径
    def resolved(self) -> "ToolProfile":
        self.template_profile = _resolve(self.template_profile)
        self.params = dict(self.params or {})
        if self.template_profile:
            self.params["template_profile_path"] = self.template_profile
        return self

    @classmethod
    def default_path(cls) -> str:
        return str(workspace_root() / "config" / "tools" / "vacuum.json")

    @classmethod
    def load(cls, path: str | None = None,
             default_id: str = "vacuum") -> "ToolProfile":
        p = Path(path) if path else Path(cls.default_path())
        if p.is_dir():
            p = p / f"{default_id}.json"
        if not p.is_absolute():
            p = (workspace_root() / p).resolve()
        if not p.exists():
            prof = cls()
            if default_id != "vacuum":
                prof.id = default_id
                prof.kind = default_id
            return prof.resolved()
        with open(p, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        parts = [PartSpec(**{k: v for k, v in d.items()
                             if k in PartSpec.__dataclass_fields__})
                 for d in (data.get("parts") or []) if isinstance(d, dict)]
        prof = cls(
            schema=int(data.get("schema", 1)),
            id=str(data.get("id") or p.stem),
            name=str(data.get("name") or p.stem),
            kind=str(data.get("kind") or default_id),
            chain=tuple(data.get("chain") or ("band", "tube", "head")),
            tip_part=str(data.get("tip_part") or "head"),
            axis_part=str(data.get("axis_part") or "tube"),
            params=dict(data.get("params") or {}),
            template_profile=str(data.get("template_profile") or ""),
            work_points=list(data.get("work_points") or []),
            parts=parts,
            note=str(data.get("note") or ""),
        )
        # 记录 profile 自身路径，便于后续重新训练模板/热加载
        prof.params.setdefault("profile_path", str(p))
        return prof.resolved()

    def save(self, path: str | None = None) -> str:
        p = Path(path) if path else Path(self.params.get("profile_path")
                                        or self.default_path())
        if not p.is_absolute():
            p = (workspace_root() / p).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data["parts"] = [asdict(x) if isinstance(x, PartSpec) else x
                         for x in self.parts]
        data["chain"] = list(self.chain)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return str(p)

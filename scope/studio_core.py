"""配置数据模型与配置驱动运行时（无 GUI 依赖，可单独测试）。

组成
----
* Region / Group / Step / VisionConfig / StudioConfig —— 与 config/studio.json 一一对应
* StudioConfig.render_overlay()  —— 按配置把框、标签、面板画到画面上
* StudioRuntime                 —— 按配置装配检测积木并逐帧运行（配置改完不用改代码）

坐标约定：所有点都存**参考帧原始像素坐标**；运行时先稳像到参考视角，
再按需透视矫正，区域矩形由几何自动换算。
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .anchor import CornerAnchor
from .cjktext import TextRenderer
from .detector_blocks import DetectContext, describe_all, make_block, BLOCKS, block_choices
from .roi import PlaneHomography, RoiConfig
from .targets import TARGETS, make_target
from .tracking import SceneTracker

DEFAULT_COLORS = [
    [235, 80, 80], [60, 200, 255], [90, 220, 90], [255, 120, 200],
    [255, 200, 60], [180, 120, 255], [120, 255, 220], [200, 200, 200],
]


# --------------------------------------------------------------------- 数据模型
@dataclass
class Region:
    id: str
    name: str
    group: str
    points: list                      # [[x, y], ...] 参考帧坐标；4 点=矩形/四边形
    note: str = ""

    def bbox(self) -> tuple:
        p = np.array(self.points, dtype=np.float32)
        x0, y0 = p.min(axis=0)
        x1, y1 = p.max(axis=0)
        return float(x0), float(y0), float(x1 - x0), float(y1 - y0)

    def center(self) -> tuple:
        p = np.array(self.points, dtype=np.float32)
        c = p.mean(axis=0)
        return float(c[0]), float(c[1])

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "group": self.group,
                "points": [[round(float(x), 1), round(float(y), 1)] for x, y in self.points],
                "note": self.note}

    @staticmethod
    def from_dict(d: dict) -> "Region":
        return Region(d["id"], d.get("name", d["id"]), d.get("group", "默认"),
                      [list(map(float, p)) for p in d["points"]], d.get("note", ""))


@dataclass
class Group:
    """一组同类区域 + 绑定的一枚检测积木 + 显示设置。"""

    id: str
    name: str
    block: str = "bright_block"
    params: dict = field(default_factory=dict)
    color: list = field(default_factory=lambda: [235, 80, 80])
    visible: bool = True
    show_label: bool = False
    fill: float = 0.10

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "block": self.block,
                "params": dict(self.params), "color": list(self.color),
                "visible": bool(self.visible), "show_label": bool(self.show_label),
                "fill": float(self.fill)}

    @staticmethod
    def from_dict(d: dict) -> "Group":
        return Group(d["id"], d.get("name", d["id"]), d.get("block", "bright_block"),
                     dict(d.get("params", {})), list(d.get("color", DEFAULT_COLORS[0])),
                     bool(d.get("visible", True)), bool(d.get("show_label", False)),
                     float(d.get("fill", 0.10)))


@dataclass
class Step:
    """一个工步：引用的区域组 + 完成条件。"""

    id: str
    name: str
    groups: list = field(default_factory=list)
    rule: str = "all"            # all | ratio | count
    value: float = 1.0           # ratio 用 0~1；count 用个数
    hint: str = ""
    enabled: bool = True

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "groups": list(self.groups),
                "rule": self.rule, "value": float(self.value), "hint": self.hint,
                "enabled": bool(self.enabled)}

    @staticmethod
    def from_dict(d: dict) -> "Step":
        return Step(d["id"], d.get("name", d["id"]), list(d.get("groups", [])),
                    d.get("rule", "all"), float(d.get("value", 1.0)),
                    d.get("hint", ""), bool(d.get("enabled", True)))


@dataclass
class VisionConfig:
    """整体视觉识别范围与显示选项。"""

    work_area: list = field(default_factory=list)   # 多边形；空=整幅
    exclude: list = field(default_factory=list)     # 排除区列表（多边形）
    show_work_area: bool = True
    show_panel: bool = True
    show_labels: bool = True
    label_mode: str = "reached"      # reached | all | none（默认只标注已达成的区域）
    overlay_alpha: float = 0.10
    anchor: dict = field(default_factory=dict)   # {"enabled":bool,"quad":[[x,y]x4],"params":{}}
    strict_eval: bool = True     # 只评估"当前工步"的检测器（省算力 + 防串扰）
    step_display: str = "current"   # 显示门控：current 只显当前工步 / keep_done 保留已完成 / all 全显
    board_quad: list = field(default_factory=list)   # 工件顶面四边形（参考帧坐标）；空=沿用 roi.json

    def to_dict(self) -> dict:
        return {"work_area": self.work_area, "exclude": self.exclude,
                "show_work_area": self.show_work_area, "show_panel": self.show_panel,
                "show_labels": self.show_labels, "label_mode": self.label_mode,
                "overlay_alpha": self.overlay_alpha, "anchor": self.anchor,
                "strict_eval": self.strict_eval, "step_display": self.step_display,
                "board_quad": self.board_quad}

    @staticmethod
    def from_dict(d: dict) -> "VisionConfig":
        return VisionConfig(list(d.get("work_area", [])), list(d.get("exclude", [])),
                            bool(d.get("show_work_area", True)),
                            bool(d.get("show_panel", True)),
                            bool(d.get("show_labels", True)),
                            d.get("label_mode", "reached"),
                            float(d.get("overlay_alpha", 0.10)),
                            dict(d.get("anchor", {})),
                            bool(d.get("strict_eval", True)),
                            d.get("step_display", "current"),
                            list(d.get("board_quad", [])))


class StudioConfig:
    """配置总入口：读写 config/studio.json，并支持从旧 roi.json 导入。"""

    VERSION = 1

    def __init__(self) -> None:
        self.video = "参考视频.mp4"
        self.reference_image = ""                # 实时相机抓拍的参考帧（优先）
        self.reference_time = 26.4
        self.rectified_size = [1300, 430]
        self.vision = VisionConfig()
        self.groups: dict[str, Group] = {}
        self.regions: list = []
        self.steps: list = []
        self.targets: dict[str, dict] = {}       # 目标定位器 id -> {"enabled":bool, "params":{...}}
        self._seq = 0
        self._tr = None                          # 懒建的 CJK 文字渲染器

    def text_renderer(self):
        """中文标签/面板用的渲染器（cv2.putText 画不出中文，会变问号）。"""
        if self._tr is None:
            self._tr = TextRenderer(size=22)
        return self._tr

    # ------------------------------------------------------------- 基本操作
    def new_id(self, prefix: str = "r") -> str:
        self._seq += 1
        return f"{prefix}{self._seq:03d}"

    def add_group(self, name: str, block: str = "bright_block", gid: str | None = None) -> Group:
        gid = gid or self.new_id("g")
        color = DEFAULT_COLORS[len(self.groups) % len(DEFAULT_COLORS)]
        g = Group(gid, name, block, {}, color)
        self.groups[gid] = g
        return g

    def add_region(self, group: str, points: list, name: str = "",
                   rid: str | None = None) -> Region:
        rid = rid or self.new_id("r")
        n = sum(1 for r in self.regions if r.group == group) + 1
        r = Region(rid, name or f"{self.groups[group].name}-{n}", group,
                   [[float(x), float(y)] for x, y in points])
        self.regions.append(r)
        return r

    def regions_of(self, group: str) -> list:
        return [r for r in self.regions if r.group == group]

    def remove_regions(self, ids: list) -> int:
        s = set(ids)
        before = len(self.regions)
        self.regions = [r for r in self.regions if r.id not in s]
        return before - len(self.regions)

    # --------------------------------------------------- 阵列克隆（画一个变一批）
    def clone_array(self, region: Region, rows: int, cols: int,
                    dx: float | None = None, dy: float | None = None,
                    naming: str = "{g}{row}-{col}") -> list:
        """把某个区域按行列阵列复制（焊环那种一片的区域就靠它）。"""
        x, y, w, h = region.bbox()
        dx = w * 1.05 if dx is None else dx
        dy = h * 1.6 if dy is None else dy
        g = self.groups[region.group]
        created = []
        for ri in range(rows):
            for ci in range(cols):
                if ri == 0 and ci == 0:
                    continue
                pts = [[px + ci * dx, py + ri * dy] for px, py in region.points]
                r = self.add_region(region.group, pts, name=f"{g.name} 第{ri + 1}行第{ci + 1}列")
                created.append(r)
        self.renumber_group(region.group)
        return created

    def renumber_group(self, group: str) -> None:
        for i, r in enumerate(self.regions_of(group), 1):
            r.name = f"{self.groups[group].name} {i}"

    # --------------------------------------------------------------- 校验
    def validate(self) -> list:
        """返回中文提示列表（空 = 无问题）。"""
        msgs = []
        if not self.regions:
            msgs.append("尚未绘制任何检测区域：先在画面上拖拽画出区域。")
        for gid, g in self.groups.items():
            if g.block not in BLOCKS:
                msgs.append(f"区域组「{g.name}」绑定了未知积木 {g.block}，请重新选择。")
            if not self.regions_of(gid):
                msgs.append(f"区域组「{g.name}」还没有任何区域，其工步无法判定。")
        used = {gid for s in self.steps for gid in s.groups}
        for gid in used:
            if gid not in self.groups:
                msgs.append(f"某工步引用了不存在的区域组 {gid}。")
        if not self.steps:
            msgs.append("尚未定义工步：至少添加一个工步，程序才知道按什么顺序判定。")
        for s in self.steps:
            if not s.groups:
                msgs.append(f"工步「{s.name}」未选择任何区域组。")
        # 区域重叠提示（同组内大幅重叠通常是间距设错了）
        for gid in self.groups:
            rs = self.regions_of(gid)
            for i in range(len(rs)):
                for j in range(i + 1, len(rs)):
                    if _iou(rs[i].bbox(), rs[j].bbox()) > 0.6:
                        msgs.append(f"区域组「{self.groups[gid].name}」中 {rs[i].name} 与 "
                                    f"{rs[j].name} 重叠过多，请检查阵列间距。")
                        break
        return msgs

    # ---------------------------------------------------------- 存取
    def to_dict(self) -> dict:
        return {
            "version": self.VERSION,
            "video": self.video,
            "reference_image": self.reference_image,
            "reference_time": self.reference_time,
            "rectified_size": self.rectified_size,
            "vision": self.vision.to_dict(),
            "targets": self.targets,
            "groups": [g.to_dict() for g in self.groups.values()],
            "regions": [r.to_dict() for r in self.regions],
            "steps": [s.to_dict() for s in self.steps],
        }

    def save(self, path: str, backup: bool = True) -> None:
        """原子写盘：先写临时文件再替换，避免拖拽时频繁保存写坏配置。"""
        path = os.path.abspath(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        if backup and os.path.exists(path):
            try:
                shutil.copy2(path, path + ".bak")
            except OSError:
                pass
        os.replace(tmp, path)

    @staticmethod
    def load(path: str) -> "StudioConfig":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        c = StudioConfig()
        c.video = d.get("video", c.video)
        c.reference_image = str(d.get("reference_image", c.reference_image) or "")
        c.reference_time = float(d.get("reference_time", c.reference_time))
        c.rectified_size = list(d.get("rectified_size", c.rectified_size))
        c.vision = VisionConfig.from_dict(d.get("vision", {}))
        for gd in d.get("groups", []):
            g = Group.from_dict(gd)
            c.groups[g.id] = g
        c.regions = [Region.from_dict(rd) for rd in d.get("regions", [])]
        c.steps = [Step.from_dict(sd) for sd in d.get("steps", [])]
        c.targets = dict(d.get("targets", {}))
        # 恢复编号计数器，避免新增区域/组时与已有 id 冲突
        used = 0
        for x in list(c.groups.keys()) + [r.id for r in c.regions]:
            tail = x[1:] if x and x[0].isalpha() else x
            if tail.isdigit():
                used = max(used, int(tail))
        c._seq = used
        return c

    # --------------------------------------------- 从旧 roi.json 导入（便于起步）
    @staticmethod
    def from_roi_json(path: str) -> "StudioConfig":
        with open(path, encoding="utf-8") as f:
            roi = json.load(f)
        c = StudioConfig()
        c.video = roi.get("video", c.video)
        c.reference_time = float(roi.get("reference_time", 26.4))
        c.rectified_size = list(roi.get("rectified_size", [1300, 430]))
        board = roi.get("roi_main_board", {}).get("quad")
        if board:
            c.vision.work_area = [[float(x), float(y)] for x, y in board]

        g_ring = c.add_group("焊环", "black_line")
        g_ring.params = {"confirm": 10, "min_history": 30}
        g_ring.color = [90, 220, 90]
        # 长边出现两次：步骤2 看"贴纸是否撕掉"，步骤3 看"尺子/手是否整条刮拉过"
        g_edge_strip = c.add_group("长边贴纸", "change")
        g_edge_strip.params = {"confirm": 15}
        g_edge_strip.color = [60, 200, 255]
        g_edge_sweep = c.add_group("长边刮拉", "checkpoint")
        g_edge_sweep.params = {"gates": 10, "source": "hand", "require_order": 1,
                               "confirm": 2, "perp_margin": 120}
        g_edge_sweep.color = [255, 200, 60]
        g_corner = c.add_group("四角螺丝", "screw_state")
        g_corner.params = {"want": "hole", "confirm": 6}
        g_corner.color = [255, 120, 200]
        g_contact = c.add_group("接触证据", "occlusion")
        g_contact.color = [200, 200, 200]
        g_contact.visible = False      # 默认不显示，避免干扰
        g_dust = c.add_group("吸尘区", "applicator_heat")
        g_dust.params = {"source": "auto", "radius_px": 90, "on": 0.6, "heat_min": 1}
        g_dust.color = [180, 120, 255]

        for r in roi.get("roi_weld_rings", []):
            c.add_region(g_ring.id, r["quad"], name=f"焊环 第{r['row'] + 1}行第{r['col'] + 1}列")
        for e in roi.get("roi_long_edges", []):
            c.add_region(g_edge_strip.id, e["quad"], name=f"{e.get('name', '长边')}贴纸")
            c.add_region(g_edge_sweep.id, e["quad"], name=f"{e.get('name', '长边')}刮拉")
        for i, k in enumerate(roi.get("roi_corners", [])):
            c.add_region(g_corner.id, k["quad"], name=k.get("name", f"角位{i + 1}"))
            c.add_region(g_contact.id, k["quad"], name=f"{k.get('name', f'角位{i + 1}')}接触")
        # 吸尘区 = 整个工件平面
        if board:
            c.add_region(g_dust.id, board, name="吸尘区（整个工件平面）")

        c.steps = [
            Step("step1", "步骤1 拆四角螺丝（孔位是否留存螺丝）", [g_corner.id], "ratio", 1.0,
                 "等待：拆除四个角的螺丝"),
            Step("step2", "步骤2 撕两长边贴纸（底色对比）", [g_edge_strip.id], "ratio", 1.0,
                 "等待：撕掉两条长边的贴纸"),
            Step("step3", "步骤3 塑料尺伸两长边（整条刮拉通过）", [g_edge_sweep.id], "ratio", 1.0,
                 "等待：用尺子/手沿长边整条走完"),
            Step("step4", "步骤4 每个焊环画线（有无黑色笔迹）", [g_ring.id], "ratio", 0.9,
                 "等待：用笔在每个焊环上画一条线"),
            Step("step5", "步骤5 吸尘器清灰（涂抹器覆盖）", [g_dust.id], "ratio", 1.0,
                 "等待：吸尘器扫过整个工件表面"),
        ]
        # 目标定位默认启用（手部很便宜；吸尘器用于涂抹热力图）
        c.targets = {
            "hand": {"enabled": True, "params": {}},
            "rod_tool": {"enabled": True, "params": {}},   # 手持棒状工具（吸尘器杆）
            "applicator": {"enabled": False, "params": {}},  # 旧方案：默认关（效果较差）
        }
        return c

    # ------------------------------------------------------------- 叠加渲染
    def render_overlay(self, frame: np.ndarray, states: dict, panel_state: dict | None = None,
                       scale: float = 1.0, points_override: dict | None = None,
                       only_groups: set | None = None,
                       skip_regions: set | None = None) -> np.ndarray:
        """按配置把区域、标签、面板画到画面上。

        ``states``: region_id -> (reached: bool, text: str)
        ``panel_state``: {"title": str, "lines": [str, ...]} 可选
        ``points_override``: region_id -> 变换后的四边形点（边角贴合 / 稳像换算后用）
        ``only_groups``: 只画这些区域组（None = 全部按 g.visible 画）。用于工步分层显示：
            做完一步只显示下一步的框与检测方式。
        ``skip_regions``: 这些区域不画（配置台拖拽时由界面自己画选中框，避免出现重影）。
        """
        img = frame
        overlay = img.copy()
        s = max(1e-6, scale)
        mode = self.vision.label_mode
        text_renderer = self.text_renderer()
        for g in self.groups.values():
            if not g.visible:
                continue
            if only_groups is not None and g.id not in only_groups:
                continue
            for r in self.regions_of(g.id):
                if skip_regions and r.id in skip_regions:
                    continue
                pts_src = (points_override or {}).get(r.id, r.points)
                pts = np.int32(np.round(np.array(pts_src) * s))
                reached = states.get(r.id, (False, ""))[0]
                # 达成 = 组颜色（默认绿），未达成 = 红
                col = tuple(int(c) for c in (g.color if reached else (90, 90, 235)))
                if g.fill > 0:
                    cv2.fillPoly(overlay, [pts], col)
                cv2.polylines(img, [pts], True, col, 2 if reached else 1, cv2.LINE_AA)
                want_label = (g.show_label and mode != "none") or \
                             (self.vision.show_labels and mode == "all") or \
                             (self.vision.show_labels and mode == "reached" and reached)
                if want_label:
                    txt = states.get(r.id, (False, ""))[1] or r.name
                    pa = np.array(pts_src, dtype=np.float32) * s
                    x, y = pa.min(axis=0)
                    text_renderer.draw(img, txt[:20], (int(x), int(y) - 18), col, 15)
        cv2.addWeighted(overlay, float(self.vision.overlay_alpha), img, 1 - float(self.vision.overlay_alpha), 0, img)

        if self.vision.show_work_area and self.vision.work_area:
            wa = np.int32(np.round(np.array(self.vision.work_area) * s))
            cv2.polylines(img, [wa], True, (255, 160, 60), 2, cv2.LINE_AA)
        for ex in self.vision.exclude:
            if ex:
                pts = np.int32(np.round(np.array(ex) * s))
                cv2.polylines(img, [pts], True, (80, 80, 80), 2, cv2.LINE_AA)

        if self.vision.show_panel and panel_state:
            lines = panel_state.get("lines", [])
            h = 40 + 30 * len(lines)
            cv2.rectangle(img, (10, 10), (10 + 520, 10 + h), (32, 32, 32), -1)
            text_renderer.draw(img, panel_state.get("title", ""), (20, 14), (255, 220, 0), 26)
            for i, ln in enumerate(lines):
                text_renderer.draw(img, ln, (20, 46 + 30 * i), (235, 235, 235), 21)
        return img

    # ------------------------------------------------------- 关卡与目标叠加
    def draw_gates(self, img: np.ndarray, blocks: dict, points_override: dict | None = None,
                   scale: float = 1.0, only_groups: set | None = None,
                   skip_regions: set | None = None) -> None:
        """把关卡积木的等分线画出来（已完成=绿，未完成=红）。

        ``only_groups`` 与 :meth:`render_overlay` 同义：只画这些组的关卡线。
        ``skip_regions`` 与 :meth:`render_overlay` 同义：拖拽中的选中框不画。
        """
        for gid, blk in blocks.items():
            if getattr(blk, "id", "") != "checkpoint":
                continue
            if only_groups is not None and gid not in only_groups:
                continue
            for r in blk.regions:
                if skip_regions and r.id in skip_regions:
                    continue
                passed = blk.passed_map(r.id)
                if passed is None:
                    continue
                pts_src = (points_override or {}).get(r.id, r.points)
                p = np.array(pts_src, dtype=np.float32) * scale
                x0, y0 = p.min(axis=0)
                x1, y1 = p.max(axis=0)
                gates = int(blk.p["gates"])
                mode = str(blk.p["axis"])
                horizontal = (mode == "horizontal") or (mode == "auto" and (x1 - x0) >= (y1 - y0))
                for k, ok in enumerate(passed):
                    if horizontal:
                        w = (x1 - x0) / gates
                        a = (int(x0 + k * w), int(y0))
                        b = (int(x0 + (k + 1) * w), int(y1))
                    else:
                        h = (y1 - y0) / gates
                        a = (int(x0), int(y0 + k * h))
                        b = (int(x1), int(y0 + (k + 1) * h))
                    col = (90, 220, 90) if ok else (90, 90, 235)
                    cv2.rectangle(img, a, b, col, 1, cv2.LINE_AA)

    def draw_targets(self, img: np.ndarray, positions: dict, scale: float = 1.0,
                     infos: dict | None = None) -> None:
        """把目标定位结果画出来（手=橙，涂抹器=青）。

        ``positions`` 必须是**与 img 同一坐标系**的点。矫正图坐标的结果请先用
        ``rect_to_ref`` 换算；参考视图坐标的结果请传 ``scale=1/ref_scale``。
        """
        colors = {"hand": (60, 200, 255), "applicator": (255, 220, 60)}
        text_renderer = self.text_renderer()
        for tid, pts in (positions or {}).items():
            col = colors.get(tid, (200, 200, 200))
            for (x, y) in pts:
                cx, cy = int(x * scale), int(y * scale)
                cv2.circle(img, (cx, cy), 16, col, 2, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), 3, col, -1)
                txt = tid if not infos or tid not in infos else f"{tid}: {infos[tid]}"
                text_renderer.draw(img, txt[:46], (cx + 18, cy - 12), col, 17)

    def describe(self) -> str:
        lines = [f"视频 {self.video}  参考帧 {self.reference_time}s",
                 f"区域组 {len(self.groups)} 个，区域 {len(self.regions)} 个，工步 {len(self.steps)} 个"]
        for g in self.groups.values():
            lines.append(f"  [{g.block}] {g.name}：{len(self.regions_of(g.id))} 个区域"
                         f"{'（不显示）' if not g.visible else ''}")
        for st in self.steps:
            lines.append(f"  工步 {st.name}：组 {st.groups} 规则 {st.rule}={st.value}")
        return "\n".join(lines)


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    return inter / max(1e-6, aw * ah + bw * bh - inter)


# --------------------------------------------------------------------- 运行时
class StudioRuntime:
    """按配置装配检测积木与目标定位并逐帧运行；配置改了不用改代码。

    关键设计：**不在工件平面上的物体（手、吸尘器）在"稳像参考视图"里定位**，
    再经单应换算到矫正图坐标参与关卡/热力判定——因为矫正图只覆盖工件平面，
    这类物体会被投影拉花，直接在矫正图里检测不可靠。
    """

    def __init__(self, cfg: StudioConfig, scale: float = 0.5, use_rectify: bool = True,
                 video_path: str | None = None) -> None:
        self.cfg = cfg
        self.scale = scale
        self.use_rectify = use_rectify
        self.video_path = str(video_path or cfg.video)
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise SystemExit(f"无法打开视频 {self.video_path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.ref_index = int(round(cfg.reference_time * self.fps))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.ref_index)
        ok, ref = self.cap.read()
        if not ok:
            raise SystemExit("无法读取参考帧")
        self.ref_frame = ref
        self.tracker = SceneTracker(ref, scale=scale)

        # 工件平面：配置里给了顶面四点就用它（配置台可编辑），否则回落到 roi.json
        self.roi = None
        if use_rectify:
            self.roi = self._make_plane()
        self.plane_source = ("studio.board_quad" if (getattr(cfg.vision, "board_quad", None)
                                                     and len(cfg.vision.board_quad) == 4)
                             else "roi.json")

        self.blocks = {}
        for g in cfg.groups.values():
            regions = cfg.regions_of(g.id)
            if regions:
                self.blocks[g.id] = make_block(g.block, regions, g.params)

        # 目标定位器（只装配启用的）
        self.targets = {}
        for tid, tcfg in cfg.targets.items():
            if not tcfg.get("enabled", False) or tid not in TARGETS:
                continue
            self.targets[tid] = make_target(tid, tcfg.get("params", {}))
        # 边角贴合（Anchor）：让预设模板自动缩放套入检测到的工件
        self.anchor = None
        self.points_override: dict = {}
        self._current_step_id = None
        self._skipped: set = set()      # 调试用：被"跳到下一步"手动放行的工步 id
        acfg = (cfg.vision.anchor or {})
        if acfg.get("enabled"):
            quad = acfg.get("quad") or cfg.vision.work_area
            if quad:
                self.anchor = CornerAnchor(quad, scale=scale, params=acfg.get("params", {}))
                self._anchor_ready = False
        self.states: dict = {}

    # ------------------------------------------------------ 热更新（配置台拖拽用）
    def rebuild_blocks(self) -> None:
        """结构变更（新增/删除区域、改组）后重建积木，不重新打开视频/跟踪。

        几何改动（拖框）不需要调用这个：积木持有的是同一批 Region 对象，
        下一帧 ``process()`` 会自动用新坐标。
        """
        self.blocks = {}
        for g in self.cfg.groups.values():
            regions = self.cfg.regions_of(g.id)
            if regions:
                self.blocks[g.id] = make_block(g.block, regions, g.params)
        self.states = {}
        self._current_step_id = None

    def reset_group(self, gid: str) -> bool:
        """重置某组的时序基线（改框后必须调用，否则旧基线会拿新区域误判）。"""
        blk = self.blocks.get(gid)
        if blk is None:
            return False
        blk.reset()
        return True

    # ------------------------------------------------------ 坐标与图像处理
    def _make_plane(self):
        """装配工件平面：优先用配置里的顶面四点，否则读 config/roi.json。

        平面决定"矫正成正视图"这一整套坐标，所以它本身必须能改——以前只能靠
        改 roi.json 里的死坐标，配置台碰不到，这是顶面长期对不上的根因之一。
        """
        bq = getattr(self.cfg.vision, "board_quad", None) or []
        rect = tuple(self.cfg.rectified_size or (1300, 430))
        if len(bq) == 4:
            try:
                return PlaneHomography(bq, rect)
            except Exception:
                pass
        roi_path = "config/roi.json"
        if os.path.exists(roi_path):
            try:
                rc = RoiConfig.load(roi_path)
                if rc.reference_time == self.cfg.reference_time:
                    return rc
            except Exception:
                pass
        return None

    def plane_label(self) -> str:
        """平面来源说明，用于界面/面板显示。"""
        if self.roi is None:
            return "未启用透视矫正"
        bq = getattr(self.cfg.vision, "board_quad", None) or []
        src = "配置里的顶面四点" if len(bq) == 4 else "roi.json 的 roi_main_board"
        return f"工件平面来自：{src}（矫正图 {self.roi.rect_size[0]}x{self.roi.rect_size[1]}）"

    def rect(self, region: Region) -> tuple:
        """参考帧坐标 -> 当前检测图（矫正图或参考视角图）里的矩形。

        启用边角贴合时，使用变换后的区域点。
        """
        pts_use = (self.points_override or {}).get(region.id, region.points)
        if self.roi is not None:
            pts = np.array(pts_use, dtype=np.float32).reshape(-1, 1, 2)
            m = cv2.perspectiveTransform(pts, self.roi.H_board).reshape(-1, 2)
            x0, y0 = m.min(axis=0)
            x1, y1 = m.max(axis=0)
            return int(x0), int(y0), int(max(1, x1 - x0)), int(max(1, y1 - y0))
        p = np.array(pts_use, dtype=np.float32)
        x0, y0 = p.min(axis=0)
        x1, y1 = p.max(axis=0)
        s = self.scale
        return (int(x0 * s), int(y0 * s), int(max(1, (x1 - x0) * s)),
                int(max(1, (y1 - y0) * s)))

    def prepare(self, frame: np.ndarray) -> np.ndarray:
        if self.roi is not None:
            return self.roi.to_rectified(frame, self.tracker.frame_to_ref_matrix())
        return self.tracker.warp_to_reference(frame)

    # -------------------------------------------------------- 目标定位换算
    def _ref_to_rect_matrix(self) -> np.ndarray | None:
        """参考视图坐标(检测倍率) -> 矫正图坐标 的单应。"""
        if self.roi is None:
            return None
        s = self.scale
        S_inv = np.diag([1.0 / s, 1.0 / s, 1.0])
        return self.roi.H_board @ S_inv

    def _work_area_in_ref(self) -> list:
        """作业区在参考视图坐标下的多边形（供涂抹器"必须靠近工件"约束使用）。"""
        wa = self.cfg.vision.work_area
        if not wa:
            return []
        s = self.scale
        return [[float(x) * s, float(y) * s] for x, y in wa]

    def _update_targets(self, ref: np.ndarray, ref_hsv: np.ndarray, ref_gray: np.ndarray,
                        t: float, force: bool = False) -> dict:
        """在稳像参考视图里定位目标，同时给出参考视图坐标与矫正图坐标两套结果。"""
        self.target_positions = {}
        self.target_positions_ref = {}
        if not self.targets:
            return self.target_positions
        H = self._ref_to_rect_matrix()
        # 只执行"当前工步的积木真正需要"的定位器（+ 其依赖），省算力；
        # force=True（诊断/试跑）时全部执行，便于观察定位是否正确
        need = None if force else self._needed_targets()
        if need is not None:
            order = [tid for tid in self.targets if tid in need]
        else:
            order = list(self.targets.keys())
        order.sort(key=lambda k: 1 if getattr(self.targets[k], "depends", None) else 0)
        for tid in order:
            tp = self.targets[tid]
            if hasattr(tp, "set_work_area"):
                tp.set_work_area(self._work_area_in_ref())
            deps = {}
            dep = getattr(tp, "depends", None)
            if dep:
                deps[dep] = list(self.target_positions_ref.get(dep, []))
            pts = tp.update(ref, ref_hsv, ref_gray, t, deps=deps)
            # 原始结果（参考视图坐标）供"悬在工件上方"的判定使用
            self.target_positions_ref[tid] = [(float(x), float(y)) for x, y in pts]
            if H is not None and pts:
                arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
                out = cv2.perspectiveTransform(arr, H).reshape(-1, 2)
                self.target_positions[tid] = [(float(x), float(y)) for x, y in out]
            else:
                self.target_positions[tid] = self.target_positions_ref[tid]
        return self.target_positions

    def process(self, frame: np.ndarray, t: float, force_targets: bool = False) -> dict:
        self.tracker.update(frame)
        img = self.prepare(frame)
        # 参考视图（稳像后、未矫正）：手 / 吸尘器等不在工件平面上的物体在这里定位
        ref = self.tracker.warp_to_reference(frame)
        ref_hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)

        # 边角贴合：先定位工件，再把所有预设区域按变换缩放套入
        if self.anchor is not None:
            if not getattr(self, "_anchor_ready", False):
                self.anchor.set_reference(ref)
                self._anchor_ready = True
            self.anchor.update(ref)
            self.points_override = {
                r.id: [tuple(map(float, p)) for p in self.anchor.transform_points(r.points)]
                for r in self.cfg.regions
            }
        else:
            self.points_override = {}

        rects = {r.id: self.rect(r) for r in self.cfg.regions}
        # 稳像参考视图里的矩形（螺丝等角位检测用它，避开主板裁剪）
        s = self.scale
        rects_ref = {}
        for r in self.cfg.regions:
            pts = np.asarray((self.points_override or {}).get(r.id, r.points),
                             dtype=np.float32) * s
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            rects_ref[r.id] = (int(x0), int(y0),
                               max(1, int(x1 - x0)), max(1, int(y1 - y0)))
        self._update_targets(ref, ref_hsv, ref_gray, t, force=force_targets)
        ctx = DetectContext(
            bgr=img,
            hsv=cv2.cvtColor(img, cv2.COLOR_BGR2HSV),
            gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
            t=t,
            rects=rects,
            rects_ref=rects_ref,
            targets=self.target_positions,
            targets_ref=self.target_positions_ref,
            ref_scale=self.scale,
            ref_bgr=ref,
            ref_hsv=ref_hsv,
            ref_gray=ref_gray,
            H_ref_to_rect=self._ref_to_rect_matrix(),
        )
        active_groups = self._active_groups()
        for gid, blk in self.blocks.items():
            if active_groups is not None and gid not in active_groups:
                continue
            blk.update(ctx)
        self.states = {}
        for g in self.cfg.groups.values():
            blk = self.blocks.get(g.id)
            for r in self.cfg.regions_of(g.id):
                if blk is None:
                    self.states[r.id] = (False, "")
                else:
                    self.states[r.id] = (blk.reached(r.id), blk.describe(r.id))
        return self.states

    def _needed_targets(self) -> set | None:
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

    def _step_ok(self, st) -> tuple:
        """单个工步的完成判定。返回 (ok, progress, n_ok, n)。

        ``self._skipped`` 里的工步视为已完成（调试时手动放行，避免卡死）。
        """
        ids = [r.id for gid in st.groups for r in self.cfg.regions_of(gid)]
        reached = [self.states.get(i, (False, ""))[0] for i in ids]
        n_ok = sum(1 for v in reached if v)
        ratio = n_ok / max(1, len(ids))
        if st.rule == "count":
            ok = n_ok >= st.value
            prog = min(1.0, n_ok / max(1.0, st.value))
        elif st.rule == "ratio":
            ok = ratio >= st.value
            prog = min(1.0, ratio / max(1e-6, st.value))
        else:
            ok = len(ids) > 0 and n_ok == len(ids)
            prog = ratio
        if st.id in self._skipped:
            ok, prog = True, 1.0
        return ok, prog, n_ok, len(ids)

    def _active_groups(self) -> set | None:
        """返回当前工步涉及的区域组；None 表示不门控（全部评估）。"""
        if not self.cfg.vision.strict_eval:
            return None
        for st in self.cfg.steps:
            if not st.enabled:
                continue
            done = self._step_ok(st)[0]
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

    def step_status(self) -> list:
        """按工步规则汇总（严格顺序：只评估第一个未完成工步）。"""
        out = []
        done_all = True
        for st in self.cfg.steps:
            ok, prog, n_ok, n = self._step_ok(st)
            active = done_all and st.enabled
            if active:
                done_all = ok
            out.append({"step": st, "ok": ok, "progress": prog, "active": active,
                        "n_ok": n_ok, "n": n, "skipped": st.id in self._skipped})
        return out

    # ------------------------------------------------- 工步状态（对外查询）
    def current_step(self):
        """当前工步 = 第一个「已启用且未完成」的工步；全部完成返回 None。

        与 :meth:`_active_groups` 同一判据，保证"在评估的"和"在显示的"永远一致。
        注意不能用 step_status() 里的 ``active``：那个字段的含义是"轮到了"，
        已完成的工步它同样是 True。
        """
        for st in self.cfg.steps:
            if not st.enabled:
                continue
            if not self._step_ok(st)[0]:
                return st
        return None

    def skip_current_step(self):
        """调试用：把当前工步标记为跳过，让后续工步立刻开始评估。

        严格门控下一旦某个工步永远判不出来（例如 ROI 还没标好），后面的工步
        就永远不会被评估、框也不会显示。这个方法给出一个人工放行的出口。
        返回被跳过的工步名；没有可跳过的返回 None。
        """
        cur = self.current_step()
        if cur is None:
            return None
        self._skipped.add(cur.id)
        self._current_step_id = None     # 强制下一个工步重建自己的基线
        return cur.name

    def clear_skips(self) -> None:
        self._skipped.clear()
        self._current_step_id = None

    def display_groups(self) -> set | None:
        """按 ``vision.step_display`` 决定显示哪些区域组；None = 不过滤（全显）。

        * ``current``   只显示当前工步的组 —— 做完一步才出现下一步的框与检测方式
        * ``keep_done`` 当前工步的组 + 已完成工步的组（完成的保留在画面上）
        * ``all``       全部按 ``g.visible`` 显示（编辑 / 调试用）
        """
        mode = getattr(self.cfg.vision, "step_display", "current") or "current"
        if mode == "all":
            return None
        keep: set = set()
        cur = self.current_step()
        if cur is not None:
            keep |= set(cur.groups)
        else:                                    # 全部完成：保留所有启用的工步
            for st in self.cfg.steps:
                if st.enabled:
                    keep |= set(st.groups)
        if mode == "keep_done":
            for st in self.cfg.steps:
                if st.enabled and self._step_ok(st)[0]:
                    keep |= set(st.groups)
        return keep

    # --------------------------------------------- 叠加显示用的坐标换算
    def _display_source(self) -> dict:
        """区域 id -> 参考帧坐标下的点（已含边角贴合的覆盖结果）。"""
        if self.points_override:
            return self.points_override
        return {r.id: r.points for r in self.cfg.regions}

    def display_points(self) -> dict:
        """区域点 -> **当前原始帧**坐标（在未矫正的画面上叠加时用）。

        少了这一步就会出现"框按参考帧坐标画在已经漂移的画面上"的错位。
        """
        return {rid: self.tracker.ref_points_to_frame(pts)
                for rid, pts in self._display_source().items()}

    def rect_points(self) -> dict:
        """区域点 -> **矫正图**坐标（在工件平面正视图上叠加时用）。"""
        src = self._display_source()
        if self.roi is None:
            s = self.scale
            return {rid: np.asarray(pts, dtype=np.float32) * s for rid, pts in src.items()}
        return {rid: cv2.perspectiveTransform(
            np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2), self.roi.H_board
        ).reshape(-1, 2) for rid, pts in src.items()}

    def run(self, start: float | None = None, limit: float | None = None,
            stride: int = 1, on_frame=None, max_frames: int | None = None,
            force_targets: bool = False):
        """按配置跑视频；``on_frame(idx, t, frame, states)`` 由调用方决定显示 / 写盘。"""
        f0 = int((start if start is not None else self.cfg.reference_time) * self.fps)
        f1 = int((start if start is not None else self.cfg.reference_time) * self.fps)
        if limit:
            f1 = f0 + int(limit * self.fps)
        f1 = min(f1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        idx = f0
        n = 0
        while idx < f1:
            ok, frame = self.cap.read()
            if not ok:
                break
            if (idx - f0) % max(1, stride) == 0:
                t = idx / self.fps
                st = self.process(frame, t, force_targets=force_targets)
                if on_frame is not None:
                    on_frame(idx, t, frame, st)
                n += 1
                if max_frames and n >= max_frames:
                    break
            idx += 1
        return n


def print_blocks() -> None:
    print(describe_all())


if __name__ == "__main__":
    print("可用积木：", [c[0] for c in block_choices()])

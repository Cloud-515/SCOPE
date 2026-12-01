"""工具无关的目标层：识别结果 + 方位 + 接触点统一成 ``ToolState``。

第一版后端复用 ``VacuumHeadDetector``（吸尘器 profile 已调好），但对外
只暴露工具无关的字段：

- ``parts``：锚点/杆身/头部等部件框
- ``axis / angle_deg / direction``：2D 轴向与朝向
- ``tip / tip_source / uncertainty_px``：接触点及其来源/不确定度
- ``contact / visibility``：是否在工作面/接触状态、可见性分级

换电批时新增 ``config/tools/driver.json`` 和一个对应的后端 profile；
调用方（HUD/追溯/动作判定）不需要改。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from .tool_profile import ToolProfile
from .vacuum_head import VacuumHeadDetector, _py


@dataclass
class ToolPart:
    name: str
    bbox: tuple | None = None
    conf: float = 0.0
    role: str = "part"
    source: str = ""


@dataclass
class ToolState:
    profile_id: str = ""
    kind: str = ""
    parts: dict = field(default_factory=dict)
    axis: tuple = (0.0, 1.0)
    angle_deg: float = 90.0
    direction: str = "down"
    tip: tuple | None = None
    tip_source: str = "none"       # visible / template / axis / band / none
    tip_conf: float = 0.0
    uncertainty_px: float = 999.0
    contact: bool = False
    contact_dist_px: float | None = None
    visibility: str = "lost"       # tip_visible / tip_inferred / body_only / band_only
    locked: bool = False
    in_work_area: bool = False
    conf: float = 0.0
    candidates: list = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["parts"] = {k: (asdict(v) if isinstance(v, ToolPart) else v)
                         for k, v in (self.parts or {}).items()}
        return _py(data)


class ToolHeadDetector:
    """通用工具检测/定位入口；当前后端为吸尘器 profile。"""

    def __init__(self, profile: ToolProfile | str | None = None,
                 input_scale: float = 1.0) -> None:
        if isinstance(profile, ToolProfile):
            self.profile = profile.resolved()
        else:
            self.profile = ToolProfile.load(
                profile if isinstance(profile, str) else None)
        params = dict(self.profile.params or {})
        if self.profile.template_profile:
            params["template_profile_path"] = self.profile.template_profile
        self.backend = VacuumHeadDetector(params, input_scale=float(input_scale))
        self.input_scale = float(input_scale)

    def reset(self) -> None:
        self.backend.reset()

    def candidates(self, *args, **kwargs):
        return self.backend.candidates(*args, **kwargs)

    def detect(self, bgr: np.ndarray, hsv: np.ndarray | None = None,
               gray: np.ndarray | None = None, t: float = 0.0,
               board_poly=None, frame_idx: int = 0) -> ToolState:
        res = self.backend.detect(bgr, hsv, gray, t=t,
                                  board_poly=board_poly,
                                  frame_idx=frame_idx)
        # 对象层：band/tube 也要能识别（只判“物件在不在/在哪”）；
        # 尖端层仍只信 backend.detect 的 head-only 结果。
        obj = None
        try:
            cs = self.backend.candidates(
                bgr, hsv, gray, t=t, frame_idx=frame_idx,
                include_rejects=False, refine=True,
                board_poly=board_poly)
            if cs:
                obj = max(cs, key=lambda c: float(c.score))
        except Exception:
            obj = None
        return self._state(res, board_poly, obj)

    # ------------------------------------------------------------ 状态组装
    def _state(self, res, board_poly=None,
               object_best=None) -> ToolState:
        head_best = res.best
        best = object_best or head_best
        parts: dict[str, ToolPart] = {}
        if best is not None:
            for name, key, role in (("band", "band_bbox", "anchor"),
                                    ("tube", "tube_bbox", "shaft"),
                                    ("head", "head_bbox", "head")):
                bbox = getattr(best, key, None)
                if bbox:
                    conf = float(getattr(best, "conf", 0.0) or
                                 best.score)
                    parts[name] = ToolPart(
                        name=name, bbox=tuple(bbox), conf=conf,
                        role=role, source=str(best.source or ""))
        tip = res.tip
        axis_src = head_best if (head_best is not None and tip is not None) else best
        axis = tuple(axis_src.axis) if axis_src is not None else (0.0, 1.0)
        # 轴线统一指向工具工作端（从胶带/握把中心指向尖端）
        if (axis_src is not None and tip is not None
                and axis_src.band_center):
            v = np.array([tip[0] - axis_src.band_center[0],
                          tip[1] - axis_src.band_center[1]], np.float32)
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                axis = (float(v[0] / n), float(v[1] / n))
        if axis[1] < 0:                       # 统一朝下（图像 y 向下）
            axis = (-axis[0], -axis[1])
        angle = math.degrees(math.atan2(axis[1], axis[0]))
        if angle > 180.0:
            angle -= 360.0
        if abs(axis[1]) >= abs(axis[0]):
            direction = "down" if axis[1] >= 0 else "up"
        else:
            direction = "right" if axis[0] >= 0 else "left"
        source = (str(getattr(head_best, "source", "none"))
                  if head_best is not None else "none")
        stage = (str(getattr(head_best, "stage", ""))
                 if head_best is not None else "")
        if tip is None:
            obj_stage = str(getattr(object_best, "stage", "")) \
                if object_best is not None else ""
            if obj_stage == "tube":
                tip_source, visibility = "none", "body_only"
            elif obj_stage == "band":
                tip_source, visibility = "none", "band_only"
            else:
                tip_source, visibility = "none", "lost"
        elif head_best is None:
            # 已丢失候选，tip 是滑行/预测值：不能当接触证据
            tip_source, visibility = "predicted", "predicted"
        elif source == "template":
            tip_source, visibility = "template", "tip_inferred"
        elif stage == "head":
            tip_source, visibility = "visible", "tip_visible"
        elif stage == "tube":
            tip_source, visibility = "axis", "body_only"
        elif stage == "band":
            tip_source, visibility = "band", "band_only"
        else:
            tip_source, visibility = "none", "lost"
        unc = 999.0
        if tip is not None:
            if tip_source == "predicted":
                unc = 60.0
            elif source == "template":
                ts = float((head_best.features or {}).get("template_conf",
                                                     res.conf))
                unc = float(np.clip(8.0 + 80.0 * (1.0 - ts), 4.0, 80.0))
            elif stage == "head":
                unc = 20.0
            elif stage == "tube":
                unc = 50.0
            else:
                unc = 80.0
        # 工作面判断直接用 tip 与多边形算，不依赖 locked 状态
        in_area = False
        if tip is not None and board_poly is not None:
            try:
                poly = np.asarray(board_poly, np.float32).reshape(-1, 2)
                in_area = cv2.pointPolygonTest(
                    poly, (float(tip[0]), float(tip[1])), False) >= 0
            except Exception:
                in_area = bool(res.in_board)
        else:
            in_area = bool(res.in_board)
        contact = bool(tip is not None and in_area and
                       visibility in ("tip_visible", "tip_inferred"))
        contact_dist = None
        if tip is not None and self.profile.work_points:
            try:
                ds = [float(np.hypot(tip[0] - float(p.get("x", p.get("u", 0))),
                                     tip[1] - float(p.get("y", p.get("v", 0)))))
                      for p in self.profile.work_points]
                if ds:
                    contact_dist = min(ds)
                    r = float(self.profile.params.get("contact_radius_px", 0.0))
                    if r > 0:
                        contact = bool(contact and contact_dist <= r)
            except Exception:
                contact_dist = None
        return ToolState(
            profile_id=self.profile.id,
            kind=self.profile.kind,
            parts=parts,
            axis=axis,
            angle_deg=float(angle),
            direction=direction,
            tip=(float(tip[0]), float(tip[1])) if tip is not None else None,
            tip_source=tip_source,
            tip_conf=float(res.conf) if tip is not None else 0.0,
            uncertainty_px=float(unc),
            contact=contact,
            contact_dist_px=contact_dist,
            visibility=visibility,
            locked=bool(res.locked),
            in_work_area=in_area,
            conf=(float(res.conf) if tip is not None
                  else float(best.score if best is not None else 0.0)),
            candidates=[c.to_dict() for c in (res.candidates or [])],
            raw={"info": res.last_info,
                 "best": best.to_dict() if best is not None else None,
                 "head": head_best.to_dict()
                 if head_best is not None else None},
        )

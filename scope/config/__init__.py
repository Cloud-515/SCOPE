"""配置层：工位（在哪看）/ 配方（看什么）/ 标定（怎么定位）三层配置。

界面只读写这一层，检测器不关心配置从哪来；``Calibration`` 与旧的
``config/roi.json`` 可互转，因此坐标变换链路保持不变。
"""
from .schema import (DETECTOR_SPECS, FUSION_MODES, GATE_MODES, SCHEMA_VERSION,
                     Calibration, CalibrationView, CameraConfig, CompleteRule,
                     GateRule, Issue, PolicyConfig, Recipe, RoiGroup, RoiQuad,
                     RuntimeConfig, Station, StepDef, StepPlan, ToleranceRule,
                     TrackingConfig, UnlockRule, calibration_to_dict,
                     coerce_params, compile_plan, ctor_kwargs, default_params,
                     detector_label, normalize_gate_mode, param_specs,
                     step_view_ids, strip_step_prefix, validate_recipe,
                     validate_station)
from .store import ConfigStore
from .roster import (OTHER_CODE, OperatorEntry, ReasonEntry, Roster,
                     ShiftEntry, default_roster, roster_from_dict,
                     roster_to_dict, validate_roster)

__all__ = [
    "DETECTOR_SPECS", "FUSION_MODES", "GATE_MODES", "SCHEMA_VERSION", "Calibration",
    "CalibrationView", "CameraConfig", "CompleteRule", "GateRule", "Issue",
    "PolicyConfig", "Recipe", "RoiGroup", "RoiQuad", "RuntimeConfig", "Station",
    "StepDef", "StepPlan", "ToleranceRule", "TrackingConfig", "UnlockRule",
    "calibration_to_dict", "coerce_params", "compile_plan", "ctor_kwargs",
    "default_params", "detector_label", "normalize_gate_mode", "param_specs",
    "step_view_ids", "strip_step_prefix", "validate_recipe", "validate_station",
    "ConfigStore",
    "OTHER_CODE", "OperatorEntry", "ReasonEntry", "Roster", "ShiftEntry",
    "default_roster", "roster_from_dict", "roster_to_dict", "validate_roster",
]

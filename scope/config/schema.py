"""配置层：工位 / 配方 / 标定 三层配置的数据结构、参数规格与校验。

设计要点
--------
- 原先写死在代码与单个 ``config/roi.json`` 里的东西拆成三层可编辑配置：
  工位（在哪看）、配方（看什么）、标定（怎么定位）。界面只读写这些结构，
  检测器不关心配置从哪来。
- ``DETECTOR_SPECS`` 是检测器参数的唯一规格来源，同时驱动：默认值、
  界面表单、合法性校验。参数的键名与 ``scope/detectors.py`` 里的构造参数
  一一对应，因此配置能直接喂给现有检测器。
- ``Calibration`` 与现有 ``scope/roi.py`` 的 ``RoiConfig`` 通过
  ``to_roi_dict()`` / ``from_roi_dict()`` 互转（沿用旧 roi.json 的字段名），
  所以坐标变换与检测链路完全不用改。
"""
from __future__ import annotations

import copy
import inspect
import json
import math
import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 3

_STEP_PREFIX = re.compile(r"^\s*步骤\s*\d+\s*[、.．:：\-]?\s*")


def strip_step_prefix(name: Any) -> str:
    """把“步骤1 四角螺丝拆装”归化成“四角螺丝拆装”。

    顺序可变之后，序号必须由数组下标实时生成，不能再写进名字里。
    """
    text = str(name or "").strip()
    cleaned = _STEP_PREFIX.sub("", text).strip()
    return cleaned or text or "工步"


# 配方里 gate.mode 的合法值与旧名映射
GATE_MODES = ("at_start", "after_step", "after_progress",
              "after_any_prev", "after_all_prev", "manual")
# 工步多视角融合方式（primary/any/all/quorum 是工步级；items_* 是 item 级）
FUSION_MODES = ("primary", "any", "all", "quorum", "items_any", "items_all")
_GATE_ALIASES = {
    "any_prev_done": "after_any_prev",
    "all_prev_done": "after_all_prev",
    "prev_progress": "after_progress",
    "prev": "after_step",
    "": "after_step",
}


def normalize_gate_mode(mode: Any) -> str:
    text = str(mode or "").strip()
    return _GATE_ALIASES.get(text, text or "after_step")

# --------------------------------------------------------------------- 参数规格
# kind: float | int | pair（二元组，如 HSV 区间）
# level: basic（常用）| advanced（进阶）
DETECTOR_SPECS: dict[str, dict[str, Any]] = {
    "corner_shim": {
        "label": "四角螺丝垫片拆装",
        "desc": ("按“亮金属核 + 头部投影”判绝对状态：有螺丝 / 已拆 / 遮挡。"
                 "不依赖拆前基线，进场即已拆的角也能直接判出。"),
        "params": [
            {"key": "want", "label": "期望方向", "kind": "choice", "default": "removed",
             "choices": ["removed", "installed", "any"], "level": "basic",
             "help": "removed=拆螺丝；installed=装螺丝；any=任意确认状态"},
            {"key": "bright_delta", "label": "亮核高于垫片的亮度差", "kind": "float",
             "default": 30.0, "lo": 8.0, "hi": 90.0, "step": 1.0, "level": "basic",
             "help": "垫片灰度取低饱和像素 35 分位，+该值作为金属亮核阈值"},
            {"key": "screw_side_frac", "label": "螺丝头短边占比", "kind": "float",
             "default": 0.20, "lo": 0.08, "hi": 0.5, "step": 0.01, "level": "basic",
             "help": "亮核短边 / 小块边长，大于该值视为螺丝头（刮痕远小于它）"},
            {"key": "screw_shadow_frac", "label": "头部投影占比", "kind": "float",
             "default": 0.22, "lo": 0.0, "hi": 0.8, "step": 0.01, "level": "basic",
             "help": "亮核正下方明显暗于垫片的像素占比；立体螺丝才有投影"},
            {"key": "settle_frames", "label": "首帧确认窗口", "kind": "int",
             "default": 36, "lo": 10, "hi": 120, "level": "basic",
             "help": "没见过“有螺丝”的角，需要窗口内 ≥80% 都是已拆才确认"},
            {"key": "confirm", "label": "状态转换确认帧", "kind": "int",
             "default": 12, "lo": 2, "hi": 60, "level": "basic",
             "help": "已见过螺丝后，连续该帧数判为另一状态即确认"},
            {"key": "patch_size", "label": "角块采样边长(px)", "kind": "int",
             "default": 80, "lo": 48, "hi": 128, "level": "advanced"},
            {"key": "search_expand", "label": "角块外扩倍数", "kind": "float",
             "default": 1.25, "lo": 1.0, "hi": 2.5, "step": 0.05, "level": "advanced",
             "help": "ROI 外扩倍数；1.2~1.4 让垫片占满小块，过大易把金属支架算进来"},
            {"key": "light_v", "label": "亮金属亮度绝对下限 V", "kind": "int",
             "default": 150, "lo": 60, "hi": 255, "level": "advanced",
             "help": "与“垫片灰度+亮度差”取较大值，防止暗场景整体误判"},
            {"key": "metal_s_max", "label": "金属饱和度上限 S", "kind": "int",
             "default": 95, "lo": 20, "hi": 255, "level": "advanced"},
            {"key": "blob_fill_min", "label": "亮核填充率下限", "kind": "float",
             "default": 0.40, "lo": 0.1, "hi": 0.95, "step": 0.01, "level": "advanced"},
            {"key": "blob_contrast_min", "label": "亮核对比度下限", "kind": "float",
             "default": 18.0, "lo": 4.0, "hi": 80.0, "step": 1.0, "level": "advanced"},
            {"key": "screw_area_frac", "label": "螺丝头面积占比", "kind": "float",
             "default": 0.020, "lo": 0.004, "hi": 0.10, "step": 0.001, "level": "advanced"},
            {"key": "screw_max_side_frac", "label": "螺丝头长边占比上限", "kind": "float",
             "default": 0.60, "lo": 0.2, "hi": 0.8, "step": 0.01, "level": "advanced"},
            {"key": "screw_shadow_area_frac", "label": "投影判定的最小面积占比",
             "kind": "float", "default": 0.008, "lo": 0.001, "hi": 0.05,
             "step": 0.001, "level": "advanced"},
            {"key": "screw_shadow_side_frac", "label": "投影判定的最小短边占比",
             "kind": "float", "default": 0.07, "lo": 0.02, "hi": 0.3,
             "step": 0.01, "level": "advanced"},
            {"key": "hole_area_frac", "label": "刮痕最小面积占比", "kind": "float",
             "default": 0.0010, "lo": 0.0002, "hi": 0.01, "step": 0.0001,
             "level": "advanced"},
            {"key": "hole_side_frac", "label": "刮痕最大短边占比", "kind": "float",
             "default": 0.18, "lo": 0.05, "hi": 0.35, "step": 0.01, "level": "advanced"},
            {"key": "hole_max_side_frac", "label": "刮痕最大长边占比", "kind": "float",
             "default": 0.34, "lo": 0.15, "hi": 0.6, "step": 0.01, "level": "advanced"},
            {"key": "hole_shadow_max", "label": "判已拆的投影上限", "kind": "float",
             "default": 0.12, "lo": 0.0, "hi": 0.5, "step": 0.01, "level": "advanced"},
            {"key": "pad_v_lo", "label": "垫片灰度下限 V", "kind": "int",
             "default": 55, "lo": 0, "hi": 150, "level": "advanced",
             "help": "垫片灰度低于/高于范围视为遮挡或未就位，本帧不判"},
            {"key": "pad_v_hi", "label": "垫片灰度上限 V", "kind": "int",
             "default": 215, "lo": 100, "hi": 255, "level": "advanced"},
            {"key": "motion_max", "label": "运动门控上限", "kind": "float", "default": 0.18,
             "lo": 0.0, "hi": 1.0, "level": "advanced",
             "help": "角块局部帧差占比超过该值视为手/工具经过，本帧不判"},
            {"key": "motion_thr", "label": "运动帧差阈值", "kind": "int", "default": 18,
             "lo": 5, "hi": 60, "level": "advanced"},
        ],
    },
    "edge_sweep": {
        "label": "两长边清理",
        "desc": "长边带内持续外观变化的分格覆盖率（可选绿色塑料尺追踪）",
        "params": [
            {"key": "bins", "label": "分格数", "kind": "int", "default": 40,
             "lo": 10, "hi": 80, "level": "basic"},
            {"key": "diff_need", "label": "颜色变化阈值", "kind": "float", "default": 45.0,
             "lo": 10.0, "hi": 90.0, "level": "basic"},
            {"key": "confirm", "label": "连续确认帧数", "kind": "int", "default": 15,
             "lo": 3, "hi": 60, "level": "basic"},
            {"key": "cover_need", "label": "完成覆盖率", "kind": "float", "default": 0.5,
             "lo": 0.2, "hi": 1.0, "level": "basic"},
            {"key": "base_frames", "label": "基线采集帧数", "kind": "int", "default": 30,
             "lo": 5, "hi": 120, "level": "advanced"},
            {"key": "hot_frac", "label": "格内变化像素占比", "kind": "float", "default": 0.12,
             "lo": 0.02, "hi": 0.5, "level": "advanced"},
            {"key": "green_h", "label": "绿色 H 区间", "kind": "pair", "default": [35, 95],
             "lo": 0, "hi": 179, "level": "advanced"},
            {"key": "green_s", "label": "绿色 S 下限", "kind": "int", "default": 80,
             "lo": 0, "hi": 255, "level": "advanced"},
            {"key": "green_v", "label": "绿色 V 下限", "kind": "int", "default": 70,
             "lo": 0, "hi": 255, "level": "advanced"},
            {"key": "green_hit", "label": "绿尺命中占比", "kind": "float", "default": 0.05,
             "lo": 0.01, "hi": 0.4, "level": "advanced"},
        ],
    },
    "edge_sticker": {
        "label": "两长边贴纸残留",
        "desc": ("按黄色贴纸的**存在性**判绝对状态：两长边都数不到贴纸即“已撕好”，"
                 "进场就撕好的板子也能直接通过。颜色用淡黄色差区分 FPC 金带与银白件。"),
        "params": [
            {"key": "hue", "label": "黄色 H 区间", "kind": "pair", "default": [25, 36],
             "lo": 0, "hi": 179, "level": "basic",
             "help": "贴纸 H≈28；FPC 金带 H≈18–24。下限不要低于 24"},
            {"key": "s_max", "label": "饱和度上限 S", "kind": "int", "default": 175,
             "lo": 40, "hi": 255, "level": "basic",
             "help": "贴纸 S≈86–100；FPC 金带 S≈200 且高光也 ≥165"},
            {"key": "s_min", "label": "饱和度下限 S", "kind": "int", "default": 55,
             "lo": 0, "hi": 150, "level": "advanced"},
            {"key": "v_min", "label": "亮度下限 V", "kind": "int", "default": 140,
             "lo": 40, "hi": 240, "level": "basic"},
            {"key": "chroma_min", "label": "色差下限 min(R,G)-B", "kind": "int", "default": 40,
             "lo": 0, "hi": 120, "level": "basic",
             "help": "银白金属≈0–30；贴纸 53–100"},
            {"key": "chroma_max", "label": "色差上限 min(R,G)-B", "kind": "int", "default": 110,
             "lo": 40, "hi": 255, "level": "basic",
             "help": "FPC 金带高光 104–146；上限切掉金带，同时保住贴纸（≤100）"},
            {"key": "area_min", "label": "贴纸最小面积", "kind": "int", "default": 400,
             "lo": 80, "hi": 5000, "level": "basic", "unit": "px²",
             "help": "矫正图 1300x430 下 60x24 的贴纸实测 635px²；FPC 碎片 <400"},
            {"key": "area_max", "label": "贴纸最大面积", "kind": "int", "default": 20000,
             "lo": 1000, "hi": 200000, "level": "advanced", "unit": "px²"},
            {"key": "side_min", "label": "短边下限", "kind": "int", "default": 12,
             "lo": 4, "hi": 60, "level": "advanced", "unit": "px"},
            {"key": "side_max", "label": "长边上限", "kind": "int", "default": 150,
             "lo": 30, "hi": 600, "level": "advanced", "unit": "px",
             "help": "整条金带是 1300px 级长条，用该上限排除"},
            {"key": "ar_max", "label": "长宽比上限", "kind": "float", "default": 6.0,
             "lo": 1.0, "hi": 20.0, "level": "advanced",
             "help": "贴纸≈2–3；真空杆等细长黄物被该值排除"},
            {"key": "fill_min", "label": "填充率下限", "kind": "float", "default": 0.35,
             "lo": 0.1, "hi": 0.95, "step": 0.01, "level": "advanced",
             "help": "垂下来折成 L 形的贴纸实测 0.67，不要设太高"},
            {"key": "trim_end", "label": "两端裁剪比例", "kind": "float", "default": 0.03,
             "lo": 0.0, "hi": 0.2, "step": 0.01, "level": "advanced",
             "help": "忽略长边两端该比例的长度，避开面板外背景/黄设备"},
            {"key": "present_need", "label": "有贴纸确认帧数", "kind": "int", "default": 3,
             "lo": 1, "hi": 30, "level": "basic"},
            {"key": "clear_need", "label": "已撕确认帧数", "kind": "int", "default": 15,
             "lo": 3, "hi": 120, "level": "basic",
             "help": "连续这么多帧看不到贴纸才判“该边已撕”；30fps 下 15 帧≈0.5s"},
            {"key": "static_px", "label": "位置稳定容差", "kind": "int", "default": 10,
             "lo": 0, "hi": 80, "level": "basic", "unit": "px",
             "help": "只把与上一帧位置相差不超过该值的块算“贴纸”；"
                     "移动的黄色吸尘杆/工具会被排除（0=关闭）"},
            {"key": "occl_col", "label": "遮挡列占比", "kind": "float", "default": 0.4,
             "lo": 0.1, "hi": 0.95, "step": 0.01, "level": "advanced",
             "help": "单列被皮肤/手套覆盖超过该比例即算“该列被遮”"},
            {"key": "occl_frac", "label": "遮挡列数占比上限", "kind": "float", "default": 0.04,
             "lo": 0.0, "hi": 0.5, "step": 0.01, "level": "advanced",
             "help": "被遮列占比超过该值：本帧记为遮挡，不计入“已撕”证据"},
            {"key": "glare_v", "label": "眩光亮度下限 V", "kind": "int", "default": 250,
             "lo": 180, "hi": 255, "level": "advanced"},
            {"key": "glare_s", "label": "眩光饱和度上限 S", "kind": "int", "default": 25,
             "lo": 0, "hi": 120, "level": "advanced"},
            {"key": "glare_frac", "label": "眩光面积占比上限", "kind": "float", "default": 0.5,
             "lo": 0.1, "hi": 1.0, "step": 0.01, "level": "advanced"},
            {"key": "close_px", "label": "闭运算核", "kind": "int", "default": 5,
             "lo": 1, "hi": 21, "level": "advanced", "unit": "px",
             "help": "把被黑缝切成两半的贴纸重新连起来"},
            {"key": "open_px", "label": "开运算核", "kind": "int", "default": 3,
             "lo": 1, "hi": 15, "level": "advanced", "unit": "px"},
        ],
    },
    "edge_checkpoint": {
        "label": "塑料尺伸两长边（关卡序列）",
        "desc": "沿长边等分关卡，要求手/工具依次通过；适合整条刮拉/擦拭",
        "params": [
            {"key": "source", "label": "判定来源", "kind": "choice", "default": "hand",
             "choices": ["hand", "motion", "applicator"], "level": "basic",
             "help": "hand=手部定位（推荐）；motion=运动前景；applicator 暂按 hand 处理"},
            {"key": "gates", "label": "关卡数量", "kind": "int", "default": 10,
             "lo": 2, "hi": 40, "level": "basic"},
            {"key": "axis", "label": "等分方向", "kind": "choice", "default": "auto",
             "choices": ["auto", "horizontal", "vertical"], "level": "advanced"},
            {"key": "band", "label": "关卡轴向容差", "kind": "float", "default": 0.7,
             "lo": 0.1, "hi": 1.0, "level": "advanced",
             "help": "目标在关卡中间该比例范围内即算通过"},
            {"key": "perp_margin", "label": "垂直方向容差", "kind": "int", "default": 120,
             "lo": 10, "hi": 600, "level": "advanced", "unit": "px",
             "help": "手/吸头悬在工件上方时的视差余量（参考视图）"},
            {"key": "require_order", "label": "要求顺序推进", "kind": "int", "default": 1,
             "lo": 0, "hi": 1, "level": "basic",
             "help": "1=通过的关卡必须连成一段，防止来回乱扫"},
            {"key": "motion_hot", "label": "运动源单格阈值", "kind": "float", "default": 0.15,
             "lo": 0.02, "hi": 0.95, "level": "advanced"},
            {"key": "confirm", "label": "单关确认帧数", "kind": "int", "default": 2,
             "lo": 1, "hi": 30, "level": "basic"},
            {"key": "needs", "label": "需要命中关卡数", "kind": "int", "default": 0,
             "lo": 0, "hi": 40, "level": "advanced",
             "help": "0=全部关卡"},
            {"key": "trim_start", "label": "起点裁剪比例", "kind": "float", "default": 0.0,
             "lo": 0.0, "hi": 0.4, "level": "advanced",
             "help": "忽略长边起始端该比例的长度，补偿手/工具中心滞后"},
            {"key": "trim_end", "label": "终点裁剪比例", "kind": "float", "default": 0.0,
             "lo": 0.0, "hi": 0.4, "level": "advanced",
             "help": "忽略长边末端该比例的长度；末端在画面边缘/手到不了时用"},
            {"key": "history", "label": "运动背景历史帧", "kind": "int", "default": 200,
             "lo": 20, "hi": 1000, "level": "advanced"},
            {"key": "var_threshold", "label": "运动背景方差阈值", "kind": "int", "default": 64,
             "lo": 8, "hi": 200, "level": "advanced"},
            {"key": "dilate", "label": "运动膨胀核", "kind": "int", "default": 3,
             "lo": 1, "hi": 15, "level": "advanced"},
        ],
    },
    "weld_mark": {
        "label": "焊环画线检验",
        "desc": "焊环区域内是否出现明显黑色像素线（工人笔迹），逐环判定",
        "params": [
            {"key": "blackhat_kernel", "label": "黑帽核尺寸", "kind": "int", "default": 13,
             "lo": 5, "hi": 31, "level": "basic", "unit": "px"},
            {"key": "blackhat_thresh", "label": "黑帽阈值", "kind": "int", "default": 45,
             "lo": 10, "hi": 120, "level": "basic"},
            {"key": "abs_min", "label": "线占比绝对下限", "kind": "float", "default": 0.028,
             "lo": 0.005, "hi": 0.08, "level": "basic"},
            {"key": "base_factor", "label": "基线倍数", "kind": "float", "default": 1.8,
             "lo": 1.1, "hi": 4.0, "level": "basic"},
            {"key": "confirm", "label": "连续确认次数", "kind": "int", "default": 10,
             "lo": 2, "hi": 40, "level": "basic"},
            {"key": "confirm_s", "label": "确认时长(秒)", "kind": "float", "default": 0.5,
             "lo": 0.0, "hi": 3.0, "level": "basic",
             "help": "0=沿用按帧确认；>0 时按时间确认，避免处理帧率变化导致松紧不一致"},
            {"key": "glare_v", "label": "眩光亮度下限 V", "kind": "int", "default": 235,
             "lo": 180, "hi": 255, "level": "advanced"},
            {"key": "glare_s", "label": "眩光饱和度上限 S", "kind": "int", "default": 45,
             "lo": 0, "hi": 120, "level": "advanced"},
            {"key": "glare_skip", "label": "眩光帧跳过占比", "kind": "float", "default": 0.55,
             "lo": 0.2, "hi": 1.0, "level": "advanced",
             "help": "环内眩光像素超过该比例时跳过本帧（不扣命中）"},
            {"key": "shrink", "label": "ROI 内缩", "kind": "int", "default": 5,
             "lo": 0, "hi": 20, "level": "advanced", "unit": "px"},
            {"key": "base_pct", "label": "基线分位", "kind": "float", "default": 25.0,
             "lo": 5.0, "hi": 60.0, "level": "advanced"},
            {"key": "history", "label": "历史长度", "kind": "int", "default": 80,
             "lo": 20, "hi": 200, "level": "advanced"},
            {"key": "warmup_frames", "label": "基线预热帧", "kind": "int", "default": 20,
             "lo": 2, "hi": 80, "level": "advanced"},
            {"key": "min_history", "label": "最少历史样本", "kind": "int", "default": 30,
             "lo": 5, "hi": 120, "level": "advanced"},
            {"key": "occlusion_ratio", "label": "遮挡保护系数", "kind": "float", "default": 0.65,
             "lo": 0.3, "hi": 0.95, "level": "advanced"},
            {"key": "min_marked_ratio", "label": "完成占比", "kind": "float", "default": 0.9,
             "lo": 0.5, "hi": 1.0, "level": "basic"},
            {"key": "preink_mode", "label": "预画线处理", "kind": "choice",
             "default": "off", "choices": ["off", "review", "accept"], "level": "basic",
             "help": "off=只认本工步新画的线；review=基线里已有线只提示、不判完成；"
                     "accept=基线里已有稳定线也计入完成"},
            {"key": "preink_abs_min", "label": "预画线占比下限", "kind": "float",
             "default": 0.018, "lo": 0.005, "hi": 0.08, "level": "advanced",
             "help": "基线绝对线像素 / 焊盘面积达到该值才算“已有线”"},
            # ---- v2：基线差分 + 焊盘掩膜 + 线形过滤 + 接触/持续状态机 ----
            {"key": "margin", "label": "环裁剪外扩", "kind": "int", "default": 4,
             "lo": 1, "hi": 12, "level": "advanced", "unit": "px"},
            {"key": "border_px", "label": "焊盘边界内收", "kind": "int", "default": 3,
             "lo": 1, "hi": 10, "level": "advanced", "unit": "px"},
            {"key": "pad_v_min", "label": "焊盘亮度下限 V", "kind": "int", "default": 150,
             "lo": 60, "hi": 220, "level": "advanced"},
            {"key": "pad_s_max", "label": "焊盘饱和度上限 S", "kind": "int", "default": 80,
             "lo": 10, "hi": 200, "level": "advanced"},
            {"key": "diff_thr", "label": "基线差分阈值", "kind": "float", "default": 26.0,
             "lo": 10.0, "hi": 80.0, "level": "basic",
             "help": "当前像素比基线暗多少算“新笔迹”"},
            {"key": "diff_k", "label": "噪声倍数", "kind": "float", "default": 1.5,
             "lo": 1.0, "hi": 6.0, "level": "advanced",
             "help": "实际阈值 = clamp(diff_thr, diff_k × 环内噪声, diff_thr_max)"},
            {"key": "diff_thr_max", "label": "差分阈值上限", "kind": "float", "default": 45.0,
             "lo": 20.0, "hi": 100.0, "level": "advanced",
             "help": "噪声估计偏大时防止阈值把真实笔迹也挡掉"},
            {"key": "line_len_min", "label": "线最短长度", "kind": "int", "default": 3,
             "lo": 2, "hi": 40, "level": "basic", "unit": "px"},
            {"key": "line_len_max", "label": "线最长长度", "kind": "int", "default": 50,
             "lo": 20, "hi": 120, "level": "advanced", "unit": "px"},
            {"key": "line_w_min", "label": "线最小宽度", "kind": "float", "default": 1.0,
             "lo": 0.5, "hi": 3.0, "level": "advanced", "unit": "px"},
            {"key": "line_w_max", "label": "线最大宽度", "kind": "float", "default": 7.0,
             "lo": 2.0, "hi": 12.0, "level": "basic", "unit": "px",
             "help": "超过该宽度判为手/笔杆/抹布，不是笔迹"},
            {"key": "line_elong", "label": "线最小长宽比", "kind": "float", "default": 1.0,
             "lo": 1.0, "hi": 8.0, "level": "advanced",
             "help": "1.0=允许点状/短划痕；笔杆和手通过宽度/持续帧数排除"},
            {"key": "line_area_min", "label": "线最小面积", "kind": "int", "default": 5,
             "lo": 2, "hi": 60, "level": "advanced", "unit": "px"},
            {"key": "edge_max", "label": "基线边缘抑制", "kind": "float", "default": 0.0,
             "lo": 0.0, "hi": 200.0, "level": "advanced",
             "help": "基线梯度高于该值的像素不算新笔迹；用于排除焊盘圆环/凹槽"},
            {"key": "ink_ratio", "label": "墨迹相对亮度上限", "kind": "float", "default": 0.70,
             "lo": 0.2, "hi": 0.9, "level": "advanced",
             "help": "当前像素 < 该比例 × 焊盘亮度才算黑墨"},
            {"key": "ink_abs_max", "label": "墨迹绝对亮度上限", "kind": "int", "default": 150,
             "lo": 40, "hi": 200, "level": "advanced"},
            {"key": "contact_dark", "label": "接触暗占比", "kind": "float", "default": 0.14,
             "lo": 0.03, "hi": 0.5, "level": "basic",
             "help": "环内明显变暗的像素超过该比例视为“手/笔压住了焊环”"},
            {"key": "contact_gain", "label": "接触亮度增益", "kind": "float", "default": 0.78,
             "lo": 0.4, "hi": 0.95, "level": "advanced"},
            {"key": "verify_s", "label": "接触后验证时长", "kind": "float", "default": 0.6,
             "lo": 0.2, "hi": 5.0, "level": "basic", "unit": "s"},
            {"key": "release_s", "label": "笔离开后确认等待", "kind": "float",
             "default": 0.5, "lo": 0.0, "hi": 3.0, "level": "basic", "unit": "s",
             "help": "最后一次接触/遮挡结束后至少等这么久，线仍存在才允许标记；不满足则一直等笔离开"},
            {"key": "quiet_s", "label": "接触后静默时长", "kind": "float", "default": 0.25,
             "lo": 0.0, "hi": 3.0, "level": "basic", "unit": "s",
             "help": "手离开后先等这么久再累计证据，滤掉笔还悬在环上的情况"},
            {"key": "persist_frames", "label": "持续帧数", "kind": "int", "default": 5,
             "lo": 2, "hi": 30, "level": "basic",
             "help": "同一像素要连续/累计出现这么多帧才算“留下的线”；移动的笔计数上不去"},
            {"key": "evid_min", "label": "线证据占比下限", "kind": "float", "default": 0.0015,
             "lo": 0.001, "hi": 0.1, "level": "basic"},
            {"key": "evidence_decay", "label": "证据衰减", "kind": "float", "default": 0.01,
             "lo": 0.0, "hi": 0.2, "level": "advanced",
             "help": "v2 用逐像素计数，此参数仅保留兼容"},
            {"key": "recheck_s", "label": "标记后复查间隔", "kind": "float", "default": 2.0,
             "lo": 0.0, "hi": 10.0, "level": "advanced", "unit": "s"},
            {"key": "unmark_on_loss", "label": "线消失可撤销", "kind": "int", "default": 0,
             "lo": 0, "hi": 1, "level": "advanced"},
            {"key": "require_contact", "label": "必须先接触", "kind": "int", "default": 1,
             "lo": 0, "hi": 1, "level": "basic",
             "help": "1=只认“先遮挡、后出现持续线”；0=允许无接触直接判线"},
            {"key": "align", "label": "环内平移对齐", "kind": "int", "default": 0,
             "lo": 0, "hi": 1, "level": "advanced"},
            {"key": "pad_align", "label": "局部梯度对齐", "kind": "int", "default": 1,
             "lo": 0, "hi": 1, "level": "advanced",
             "help": "用梯度模板匹配做逐环整数平移，消除跟踪残差；静止帧不做重采样"},
            {"key": "ecc_align", "label": "ECC 旋转/缩放对齐", "kind": "int", "default": 1,
             "lo": 0, "hi": 1, "level": "advanced",
             "help": "v3 已由梯度模板匹配取代，仅保留兼容"},
            {"key": "ecc_cc_min", "label": "ECC 最低相关度", "kind": "float", "default": 0.25,
             "lo": 0.0, "hi": 0.95, "level": "advanced"},
            {"key": "idle_stride", "label": "空闲环轮询间隔", "kind": "int", "default": 3,
             "lo": 1, "hi": 10, "level": "advanced",
             "help": "未接触的环每 N 帧检查一次接触（1=每帧），其余帧完全跳过"},
            {"key": "marked_stride", "label": "已标记环轮询间隔", "kind": "int", "default": 3,
             "lo": 1, "hi": 10, "level": "advanced",
             "help": "已标记的环每 N 帧做一次接触检查，完整复查仍按“标记后复查间隔”"},
            {"key": "align_stride", "label": "对齐重算间隔", "kind": "int", "default": 2,
             "lo": 1, "hi": 5, "level": "advanced",
             "help": "焊盘质心/ECC 对齐每 N 帧重算一次，中间帧复用上次结果"},
            {"key": "ecc_period_s", "label": "ECC 最短间隔", "kind": "float", "default": 1.0,
             "lo": 0.0, "hi": 5.0, "level": "advanced", "unit": "s",
             "help": "验证阶段的 ECC 对齐最多每 N 秒做一次；已标记环固定按复查间隔"},
            {"key": "noise_period_s", "label": "噪声学习间隔", "kind": "float", "default": 0.5,
             "lo": 0.0, "hi": 5.0, "level": "advanced", "unit": "s",
             "help": "空闲环学习差分噪声的最短间隔（每帧有额外预算上限）"},
            {"key": "base_budget", "label": "基线完成预算", "kind": "int", "default": 4,
             "lo": 1, "hi": 16, "level": "advanced",
             "help": "每帧最多完成几个环的基线构建，避免解锁前集中算 52 环造成顿挫"},
            {"key": "order_gate", "label": "行优先顺序门控", "kind": "int", "default": 1,
             "lo": 0, "hi": 1, "level": "basic",
             "help": "1=严格按 R0C0→R0C1→…→R3C12 逐个通过；乱序候选过期丢弃"},
            {"key": "candidate_ttl", "label": "顺序候选有效期", "kind": "float",
             "default": 60.0, "lo": 0.5, "hi": 120.0, "level": "advanced", "unit": "s",
             "help": "候选线证据持续复查；真线会一直保留，伪笔划自动清除"},
            {"key": "order_col_dir", "label": "每行列方向", "kind": "int", "default": 1,
             "lo": -1, "hi": 1, "level": "basic",
             "help": "1=每行从左到右；-1=从右到左（按现场实际绘制方向）"},
            {"key": "order_stall_s", "label": "等待补做判定", "kind": "float",
             "default": 3.0, "lo": 0.5, "hi": 30.0, "level": "advanced", "unit": "s",
             "help": "当前环无候选、后面已有候选时，超过该时长标为待补做并允许继续"},
            # ---- v3：稳健化（解锁前重建基线 / 黑帽增量 / 候选新鲜度） ----
            {"key": "contact_blob", "label": "接触成块下限", "kind": "float", "default": 0.28,
             "lo": 0.0, "hi": 0.8, "level": "advanced",
             "help": "焊盘亮核内最大连通暗块占比达到该值才算“被压住”，防止环框里的黑边/印刷暗记把接触判据卡死"},
            {"key": "glare_blocks", "label": "眩光帧作废", "kind": "int", "default": 0,
             "lo": 0, "hi": 1, "level": "advanced",
             "help": "0=眩光帧仍可用于找“绝对暗”的墨线（推荐）；1=旧行为，眩光占比超限直接跳过"},
            {"key": "ink_no_contact", "label": "允许无接触判线", "kind": "int", "default": 1,
             "lo": 0, "hi": 1, "level": "basic",
             "help": "1=细笔尖没压暗焊盘时也可凭“未遮挡+持续细线”判定；仍要求逐像素持续多帧"},
            {"key": "persist_dilate", "label": "证据膨胀像素", "kind": "int", "default": 1,
             "lo": 0, "hi": 2, "level": "advanced",
             "help": "累计持续证据前把线掩膜膨胀 N 像素，容忍跟踪/对齐的亚像素抖动"},
            {"key": "align_px", "label": "局部对齐搜索半径", "kind": "int", "default": 6,
             "lo": 2, "hi": 20, "level": "advanced", "unit": "px",
             "help": "梯度模板匹配的平移搜索半径；超出该范围的漂移交给整幅跟踪"},
            {"key": "bh_delta", "label": "黑帽相对增量", "kind": "float", "default": 25.0,
             "lo": 5.0, "hi": 120.0, "level": "advanced",
             "help": "当前黑帽响应 − 基线黑帽响应×曝光增益；只保留“基线里没有的细暗线”，避免曝光变化把印刷暗记当笔迹"},
            {"key": "candidate_fresh_s", "label": "候选证据保留时长", "kind": "float",
             "default": 2.0, "lo": 0.3, "hi": 10.0, "level": "advanced", "unit": "s",
             "help": "游标轮到候选环时，持续证据必须仍在这个时长内出现过，否则视为幽灵候选丢弃"},
            {"key": "verify_grace_s", "label": "验证宽限时长", "kind": "float",
             "default": 1.0, "lo": 0.0, "hi": 5.0, "level": "advanced", "unit": "s",
             "help": "到点检查失败但证据只断 1~2 帧时，继续每帧复查的宽限时长；宽限结束才清零重来"},
            {"key": "ink_lookahead", "label": "无接触检测前瞻环数", "kind": "int",
             "default": 6, "lo": 0, "hi": 20, "level": "advanced",
             "help": "只允许顺序游标后 N 个环走“无接触判线”，远处环等游标接近再验，避免光照瞬变造成提前候选"},
            {"key": "pad_inside", "label": "线在焊盘内比例", "kind": "float",
             "default": 0.50, "lo": 0.0, "hi": 1.0, "level": "advanced",
             "help": "连通域至少这么多像素落在焊盘亮区，挡掉笔杆横穿焊盘"},
            {"key": "settle_frames", "label": "停稳判定帧数", "kind": "int",
             "default": 5, "lo": 2, "hi": 20, "level": "advanced",
             "help": "最近 N 帧线的面积/质心基本不变，才认为工人已经画完停笔"},
            {"key": "settle_tol", "label": "停稳面积容差", "kind": "float",
             "default": 6.0, "lo": 0.5, "hi": 30.0, "level": "advanced", "unit": "px",
             "help": "前后半段线面积中位数差超过该值，判为还在运笔"},
            {"key": "max_line_ratio", "label": "线长/焊盘直径上限", "kind": "float",
             "default": 1.15, "lo": 0.5, "hi": 3.0, "level": "advanced",
             "help": "线长度超过焊盘直径的该倍数，视为笔杆/工具横穿"},
        ],
    },
    "dust_coverage": {
        "label": "全局吸尘清扫",
        "desc": "帧差找运动块 → 取吸嘴作用点 → 只累计作用点圆盘的覆盖率",
        "params": [
            {"key": "mode", "label": "运动检测方式", "kind": "choice", "default": "framediff",
             "choices": ["framediff", "mog2"], "level": "basic",
             "help": "framediff=矫正图帧差（推荐）；mog2=旧背景模型"},
            {"key": "diff_thr", "label": "帧差阈值", "kind": "int", "default": 30,
             "lo": 8, "hi": 120, "level": "basic"},
            {"key": "min_area", "label": "运动块最小面积", "kind": "int", "default": 300,
             "lo": 50, "hi": 10000, "level": "advanced", "unit": "px"},
            {"key": "max_area", "label": "运动块最大面积", "kind": "int", "default": 80000,
             "lo": 5000, "hi": 400000, "level": "advanced", "unit": "px"},
            {"key": "tip_gate", "label": "作用点跳变门限", "kind": "int", "default": 150,
             "lo": 30, "hi": 600, "level": "advanced", "unit": "px"},
            {"key": "radius_px", "label": "作用半径", "kind": "int", "default": 70,
             "lo": 10, "hi": 300, "level": "basic", "unit": "px",
             "help": "吸头/棉头的有效作用半径（矫正图像素）"},
            {"key": "heat_min", "label": "计入覆盖的经过次数", "kind": "int", "default": 1,
             "lo": 1, "hi": 20, "level": "basic"},
            {"key": "decay", "label": "热量衰减", "kind": "int", "default": 0,
             "lo": 0, "hi": 20, "level": "advanced"},
            {"key": "settle_s", "label": "开闸后静默", "kind": "float", "default": 0.5,
             "lo": 0.0, "hi": 5.0, "level": "basic", "unit": "s"},
            {"key": "prefer_tool", "label": "优先黄黑工具色", "kind": "int", "default": 1,
             "lo": 0, "hi": 1, "level": "basic",
             "help": "1=在运动块里找黄黑吸嘴的最低点；0=直接用运动块最低点"},
            {"key": "tool_h", "label": "工具黄段 H 区间", "kind": "pair", "default": [20, 45],
             "lo": 0, "hi": 179, "level": "advanced"},
            {"key": "tool_s", "label": "工具黄段 S 下限", "kind": "int", "default": 70,
             "lo": 0, "hi": 255, "level": "advanced"},
            {"key": "tool_v", "label": "工具黄段 V 下限", "kind": "int", "default": 80,
             "lo": 0, "hi": 255, "level": "advanced"},
            {"key": "tip_band", "label": "最低点取点比例", "kind": "float", "default": 0.08,
             "lo": 0.01, "hi": 0.5, "level": "advanced"},
            {"key": "glove_rb", "label": "手套 R-B 下限", "kind": "int", "default": 15,
             "lo": 0, "hi": 80, "level": "advanced"},
            {"key": "glove_s_max", "label": "手套饱和度上限", "kind": "int", "default": 110,
             "lo": 20, "hi": 255, "level": "advanced",
             "help": "手套是浅色暖调，S 太高会把手套和粉红电芯混在一起"},
            {"key": "glove_v_min", "label": "手套亮度下限", "kind": "int", "default": 120,
             "lo": 40, "hi": 255, "level": "advanced"},
            {"key": "glove_min_area", "label": "手套最小面积", "kind": "int", "default": 200,
             "lo": 20, "hi": 5000, "level": "advanced", "unit": "px"},
            {"key": "tool_gate", "label": "工具离手上限", "kind": "int", "default": 180,
             "lo": 40, "hi": 600, "level": "advanced", "unit": "px"},
            {"key": "motion_min", "label": "最低运动占比", "kind": "float", "default": 0.002,
             "lo": 0.0, "hi": 0.05, "level": "advanced",
             "help": "低于该前景占比说明手/吸嘴不在动，不刷热区"},
            {"key": "down_scale", "label": "热力图降采样", "kind": "int", "default": 4,
             "lo": 1, "hi": 8, "level": "advanced"},
            {"key": "cells", "label": "旧版分格数", "kind": "int", "default": 40,
             "lo": 10, "hi": 80, "level": "advanced"},
            {"key": "cell_hot", "label": "旧版格内热点占比", "kind": "float", "default": 0.25,
             "lo": 0.05, "hi": 0.8, "level": "advanced"},
            {"key": "confirm", "label": "旧版连续计数阈值", "kind": "int", "default": 15,
             "lo": 3, "hi": 60, "level": "advanced"},
            {"key": "cover_need", "label": "完成覆盖率", "kind": "float", "default": 0.85,
             "lo": 0.3, "hi": 1.0, "level": "basic"},
            {"key": "learn_rate", "label": "旧版背景学习率", "kind": "float", "default": 0.02,
             "lo": 0.001, "hi": 0.2, "level": "advanced"},
            {"key": "var_threshold", "label": "旧版方差阈值", "kind": "int", "default": 64,
             "lo": 8, "hi": 200, "level": "advanced"},
            {"key": "history", "label": "旧版背景历史帧", "kind": "int", "default": 200,
             "lo": 20, "hi": 1000, "level": "advanced"},
            {"key": "dilate", "label": "膨胀核", "kind": "int", "default": 7,
             "lo": 1, "hi": 15, "level": "advanced"},
            {"key": "global_limit", "label": "整幅运动上限", "kind": "float", "default": 0.40,
             "lo": 0.1, "hi": 0.9, "level": "advanced"},
            # ---- v3：分区清扫面 + 吸嘴扫掠 + 接触门控 ----
            {"key": "zone_mode", "label": "分区判定", "kind": "int", "default": 1,
             "lo": 0, "hi": 1, "level": "basic",
             "help": "1=按清扫面分区判定并列出缺区；0=沿用整幅覆盖阈值"},
            {"key": "zone_rows", "label": "分区行数", "kind": "int", "default": 3,
             "lo": 1, "hi": 6, "level": "basic"},
            {"key": "zone_cols", "label": "分区列数", "kind": "int", "default": 8,
             "lo": 1, "hi": 16, "level": "basic"},
            {"key": "zone_need", "label": "单区覆盖率", "kind": "float", "default": 0.75,
             "lo": 0.05, "hi": 1.0, "level": "basic",
             "help": "一个分区至少被吸嘴扫过这么大比例才算 visited"},
            {"key": "zone_pass_ratio", "label": "通过分区比例", "kind": "float", "default": 0.0,
             "lo": 0.0, "hi": 1.0, "level": "basic",
             "help": "0=沿用「完成判据/阈值」（cover_need）；>0 时覆盖该值"},
            {"key": "hard_min", "label": "最差分区下限", "kind": "float", "default": 0.30,
             "lo": 0.0, "hi": 1.0, "level": "advanced",
             "help": "任何一个分区低于该覆盖率直接判未完成，避免 85% 平均掉一个空白角"},
            {"key": "passes_need", "label": "要求清扫遍数", "kind": "int", "default": 1,
             "lo": 1, "hi": 3, "level": "advanced"},
            {"key": "pass_hits", "label": "单遍经过次数", "kind": "int", "default": 0,
             "lo": 0, "hi": 5, "level": "advanced",
             "help": "0=沿用 heat_min；像素被扫过几次算覆盖"},
            {"key": "capsule_w_px", "label": "吸头足迹宽度", "kind": "int", "default": 80,
             "lo": 10, "hi": 240, "level": "advanced", "unit": "px",
             "help": "吸嘴扫掠胶囊宽度（矫正图像素）；0=用 2×radius_px"},
            {"key": "contact_motion_min", "label": "接触局部运动下限", "kind": "float",
             "default": 0.008, "lo": 0.0, "hi": 0.2, "level": "advanced",
             "help": "吸嘴周围窗口内帧差占比低于该值视为没接触板面"},
            {"key": "paint_gap_s", "label": "断笔容忍时长", "kind": "float", "default": 0.35,
             "lo": 0.0, "hi": 2.0, "level": "advanced", "unit": "s",
             "help": "短暂丢失/漏检时保留上一笔，超过该时长才重新起头，避免覆盖呈点状"},
            {"key": "min_step_px", "label": "有效推进距离", "kind": "float", "default": 6.0,
             "lo": 1.0, "hi": 50.0, "level": "advanced", "unit": "px"},
            {"key": "max_speed_px_s", "label": "吸嘴最大速度", "kind": "float",
             "default": 2200.0, "lo": 200.0, "hi": 6000.0, "level": "advanced",
             "unit": "px/s", "help": "超过该速度视为误检跳变，不画连接线"},
            {"key": "dwell_cap_s", "label": "驻留计时上限", "kind": "float", "default": 0.6,
             "lo": 0.0, "hi": 3.0, "level": "advanced", "unit": "s",
             "help": "原地停留超过该时长后不再累加热度，防止停在一个点刷满"},
            {"key": "tip_conf_min", "label": "吸头置信度下限", "kind": "float", "default": 0.35,
             "lo": 0.0, "hi": 1.0, "level": "advanced"},
            {"key": "allow_hand_fallback", "label": "找不到吸嘴时退回手套", "kind": "int",
             "default": 0, "lo": 0, "hi": 1, "level": "advanced",
             "help": "默认关：防止其它工序的手部动作被算成吸尘"},
            {"key": "clean_margin_px", "label": "清扫面内缩", "kind": "int", "default": 2,
             "lo": 0, "hi": 40, "level": "advanced", "unit": "px"},
            {"key": "clean_y_max", "label": "清扫面下边界(比例)", "kind": "float",
             "default": 1.0, "lo": 0.3, "hi": 1.0, "level": "advanced",
             "help": "1=整幅矫正图；例如 0.80 表示只统计上 80%，把蓝色前脸排除"},
            {"key": "confirm_s", "label": "完成确认时长", "kind": "float", "default": 1.0,
             "lo": 0.0, "hi": 5.0, "level": "advanced", "unit": "s",
             "help": "分区条件持续满足这么久才判 OK，避免边界抖动"},
            {"key": "tip_dx", "label": "吸嘴口 X 修正", "kind": "int", "default": 0,
             "lo": -200, "hi": 200, "level": "advanced", "unit": "px"},
            {"key": "tip_dy", "label": "吸嘴口 Y 修正", "kind": "int", "default": 0,
             "lo": -200, "hi": 200, "level": "advanced", "unit": "px"},
            {"key": "overlay_period_s", "label": "叠加层刷新间隔", "kind": "float",
             "default": 0.1, "lo": 0.0, "hi": 0.5, "level": "advanced", "unit": "s"},
            {"key": "nozzle_stride", "label": "吸头定位间隔", "kind": "int", "default": 2,
             "lo": 1, "hi": 5, "level": "advanced",
             "help": "每 N 帧更新一次吸头定位，中间帧沿用；1=每帧"},
            # ---- v4：焊环框探针（推荐默认） ----
            {"key": "probe_mode", "label": "吸尘判定方式", "kind": "choice",
             "default": "rings", "choices": ["rings", "nozzle"], "level": "basic",
             "help": "rings=52 个焊环框做遮挡探针，不依赖吸头跟踪；nozzle=旧的吸头模式"},
            {"key": "ring_rel_gain", "label": "环框相对变暗阈值", "kind": "float",
             "default": 0.75, "lo": 0.3, "hi": 0.98, "level": "advanced",
             "help": "环框亮度 / 整幅亮度 低于该比例视为被吸尘器遮挡"},
            {"key": "ring_dark_delta", "label": "暗像素增幅阈值", "kind": "float",
             "default": 0.30, "lo": 0.02, "hi": 0.9, "level": "advanced"},
            {"key": "ring_diff_frac", "label": "结构变化占比阈值", "kind": "float",
             "default": 0.30, "lo": 0.02, "hi": 0.9, "level": "advanced"},
            {"key": "ring_diff_thr", "label": "结构变化灰度差", "kind": "int",
             "default": 25, "lo": 5, "hi": 80, "level": "advanced"},
            {"key": "ring_confirm", "label": "遮挡确认帧数", "kind": "int", "default": 3,
             "lo": 1, "hi": 20, "level": "basic"},
            {"key": "ring_base_frames", "label": "环框基线样本数", "kind": "int",
             "default": 12, "lo": 3, "hi": 60, "level": "advanced"},
            {"key": "ring_base_stride", "label": "基线采样间隔", "kind": "int",
             "default": 5, "lo": 1, "hi": 20, "level": "advanced"},
            {"key": "ring_margin", "label": "环框外扩", "kind": "int", "default": 2,
             "lo": 0, "hi": 20, "level": "advanced", "unit": "px"},
            # ---- v6：吸尘器锁定 / 接触门控 ----
            {"key": "tool_mode", "label": "吸尘器锁定方式", "kind": "choice",
             "default": "off",
             "choices": ["hose", "hose_wand", "head_shadow",
                         "head_gate", "off"],
             "level": "basic",
             "help": "hose=黑色波纹软管+管端最低点（实验，需现场验证）；"
                     "hose_wand=旧黄胶带+灰管+手套；"
                     "head_shadow=吸尘头强定位影子模式（只画 HUD/记追溯，"
                     "不参与吸尘判据）；"
                     "head_gate=head 尖端可信时软限制环探针（实验，需现场"
                     "验证）；失效回退音频；off=只用环探针"},
            {"key": "tool_stride", "label": "锁定跟踪间隔", "kind": "int",
             "default": 2, "lo": 1, "hi": 5, "level": "advanced",
             "help": "每 N 帧更新一次吸尘器锁定/LK；中间帧沿用上一次结果"},
            {"key": "head_stride", "label": "吸尘头强定位间隔", "kind": "int",
             "default": 2, "lo": 1, "hi": 5, "level": "advanced",
             "help": "每 N 帧更新一次吸尘头强定位；影子模式默认隔帧，"
                     "性能不够时再调大"},
            {"key": "head_conf_min", "label": "head 门控置信度下限",
             "kind": "float", "default": 0.85, "lo": 0.0, "hi": 1.0,
             "level": "advanced",
             "help": "head_gate 模式：模板匹配置信度低于该值时回退音频/旧工具，"
                     "避免错误尖端限制环探针"},
            {"key": "head_gate_frames", "label": "head 门控确认帧数",
             "kind": "int", "default": 2, "lo": 1, "hi": 15,
             "level": "advanced",
             "help": "连续 N 帧 head 尖端可信才启用位置门控；防止单帧误检"},
            {"key": "head_gate_hold_s", "label": "head 门控保持时长",
             "kind": "float", "default": 0.3, "lo": 0.0, "hi": 2.0,
             "level": "advanced", "unit": "s",
             "help": "head 短暂丢失时保持门控这么久；超时回退音频，避免死锁"},
            {"key": "head_gate_use_rows", "label": "head 门控按排限制",
             "kind": "int", "default": 1, "lo": 0, "hi": 1,
             "level": "advanced",
             "help": "1=吸尘按排扫，只允许 head 所在排 ±row_pad 的环；"
                     "0=用圆形距离"},
            {"key": "head_gate_row_pad", "label": "head 门控排容差",
             "kind": "int", "default": 1, "lo": 0, "hi": 3,
             "level": "advanced",
             "help": "允许 head 所在排上下各多少排；1=当前排±1"},
            {"key": "tool_conf_min", "label": "吸尘器置信度下限", "kind": "float",
             "default": 0.35, "lo": 0.0, "hi": 1.0, "level": "advanced"},
            {"key": "tool_lock_frames", "label": "锁定连续命中帧数", "kind": "int",
             "default": 3, "lo": 1, "hi": 15, "level": "advanced"},
            {"key": "tool_gap_s", "label": "吸尘器丢失解锁(s)", "kind": "float",
             "default": 0.5, "lo": 0.1, "hi": 3.0, "level": "advanced", "unit": "s"},
            {"key": "tool_need_s", "label": "完成所需板内接触时长", "kind": "float",
             "default": 1.0, "lo": 0.0, "hi": 10.0, "level": "basic", "unit": "s",
             "help": "吸嘴尖在板内累计这么久才允许判 OK，杜绝没吸尘就 done"},
            {"key": "ring_tool_pad_px", "label": "环框-吸嘴邻域半径", "kind": "int",
             "default": 110, "lo": 20, "hi": 300, "level": "basic", "unit": "px",
             "help": "只有被跟踪吸嘴邻域内的环才参与遮挡计数"},
            {"key": "ring_base_motion", "label": "基线采样运动上限", "kind": "float",
             "default": 0.05, "lo": 0.0, "hi": 0.5, "level": "advanced",
             "help": "环框帧间变化占比低于该值才入基线，避免手/笔写进基线"},
            {"key": "ring_base_min", "label": "接触时最少基线样本", "kind": "int",
             "default": 3, "lo": 1, "hi": 30, "level": "advanced"},
            {"key": "max_new_per_frame", "label": "单帧最多新增环数", "kind": "int",
             "default": 4, "lo": 1, "hi": 20, "level": "advanced",
             "help": "单帧新增超过该值判为光照/手臂整体事件，整帧丢弃"},
            {"key": "ring_row_gate", "label": "按排顺序门控", "kind": "int",
             "default": 1, "lo": 0, "hi": 1, "level": "basic",
             "help": "吸尘器从上排往下排扫，下一排要等上一排走完 ring_row_need 才计数"},
            {"key": "ring_row_need", "label": "上一排完成比例", "kind": "float",
             "default": 0.85, "lo": 0.0, "hi": 1.0, "level": "advanced"},
            {"key": "ring_row_stall_s", "label": "上排停滞放行(s)", "kind": "float",
             "default": 3.0, "lo": 0.0, "hi": 20.0, "level": "advanced", "unit": "s",
             "help": "上排这么久没有新增时放行下一排，避免卡死"},
            {"key": "tool_band_h", "label": "胶带 H 区间", "kind": "pair",
             "default": [18, 40], "lo": 0, "hi": 179, "level": "advanced"},
            {"key": "tool_band_s", "label": "胶带 S 下限", "kind": "int",
             "default": 110, "lo": 30, "hi": 255, "level": "advanced"},
            {"key": "tool_band_v", "label": "胶带 V 下限", "kind": "int",
             "default": 110, "lo": 30, "hi": 255, "level": "advanced"},
            {"key": "tool_grey_s", "label": "灰管 S 上限", "kind": "int",
             "default": 40, "lo": 5, "hi": 120, "level": "advanced"},
            {"key": "tool_grey_v", "label": "灰管 V 区间", "kind": "pair",
             "default": [90, 210], "lo": 0, "hi": 255, "level": "advanced"},
            {"key": "tool_hand_px", "label": "胶带-手套距离上限", "kind": "int",
             "default": 180, "lo": 40, "hi": 500, "level": "advanced", "unit": "px"},
            {"key": "tool_tip_len", "label": "胶带-吸嘴尖参考长度", "kind": "int",
             "default": 55, "lo": 20, "hi": 160, "level": "advanced", "unit": "px"},
            {"key": "audio_mode", "label": "吸尘器音频门控", "kind": "int",
             "default": 1, "lo": 0, "hi": 1, "level": "advanced",
             "help": "已标记为待取消：1=兼容旧配方；新方案应改为视觉软管/吸嘴，"
                     "在视觉验收通过前不要关闭，否则环探针会提前计数"},
            {"key": "audio_tone_hz", "label": "电机特征音频率", "kind": "float",
             "default": 697.0, "lo": 80.0, "hi": 3000.0, "level": "advanced", "unit": "Hz"},
            {"key": "audio_spike_ratio", "label": "启动尖峰能量比", "kind": "float",
             "default": 1000.0, "lo": 50.0, "hi": 20000.0, "level": "advanced",
             "help": "电机启动涌入尖峰；尖峰回落后才视为稳定运行（对应吸头接触板面）"},
            {"key": "audio_on_ratio", "label": "运行能量比下限", "kind": "float",
             "default": 6.0, "lo": 2.0, "hi": 1000.0, "level": "advanced"},
            {"key": "audio_need_s", "label": "完成所需吸尘运行时长", "kind": "float",
             "default": 1.0, "lo": 0.0, "hi": 10.0, "level": "basic", "unit": "s"},
            {"key": "audio_hold_s", "label": "稳定运行确认时长", "kind": "float",
             "default": 0.2, "lo": 0.0, "hi": 2.0, "level": "advanced", "unit": "s",
             "help": "电机进入稳态后再等这么久才开闸，避免吸头还没到板面就计数"},
        ],
    },
    "marker_tip": {
        "label": "电批批头定位",
        "desc": ("用相机上的六棱台帽图码（ArUco Board）定位电批批头尖端；"
                 "先在「工位 → 相机 → 标记定位」里启用、选好帽版本并填尖端偏移。"
                 "只输出批头位置，不判定锁付动作。"),
        "params": [
            {"key": "hold_s", "label": "连续识别时长", "kind": "float",
             "default": 0.3, "lo": 0.0, "hi": 30.0, "step": 0.1,
             "unit": "s", "level": "basic",
             "help": "批头持续被识别达到该时长才判定完成；0=第一帧识别到就完成"},
            {"key": "require_stable", "label": "要求位姿稳定", "kind": "int",
             "default": 0, "lo": 0, "hi": 1, "level": "basic",
             "help": "1=只接受多帧稳定（stable）的位姿；0=检测到即可用"},
        ],
    },
}

# 检测器类型 -> 它属于工序状态机的哪一步（步骤顺序由配方决定）
DETECTOR_STEP_KEY = {
    "corner_shim": "corners",
    "edge_sweep": "edges",
    "edge_sticker": "edges",
    "edge_checkpoint": "edge_ruler",
    "weld_mark": "weld",
    "dust_coverage": "vacuum",
    "marker_tip": "marker",
}

# 检测器 -> 它需要哪一类 ROI（用于校验配方引用的 ROI 组是否齐全）
DETECTOR_ROI_KIND = {
    "corner_shim": "zones",
    "edge_sweep": "bands",
    "edge_sticker": "bands",
    "edge_checkpoint": "bands",
    "weld_mark": "grid",
    "dust_coverage": "plane",
}
_ROI_KIND_LABELS = {
    "zones": "区域块",
    "bands": "长条区域",
    "grid": "网格区域",
    "plane": "整板区域",
}

# 检测器 -> 默认工艺阶段（仅用于分组统计；顺序仍由数组决定）
_DEFAULT_PHASE = {
    "corner_shim": "装配",
    "edge_sweep": "装配",
    "edge_sticker": "装配",
    "edge_checkpoint": "装配",
    "weld_mark": "检验",
    "dust_coverage": "清洁",
    "marker_tip": "定位",
}


def param_specs(detector: str) -> list[dict]:
    return list(DETECTOR_SPECS.get(detector, {}).get("params", []))


def default_params(detector: str) -> dict:
    return {p["key"]: (list(p["default"]) if isinstance(p["default"], list) else p["default"])
            for p in param_specs(detector)}


def detector_label(detector: str) -> str:
    return DETECTOR_SPECS.get(detector, {}).get("label", detector)


# --------------------------------------------------------------------- 数据结构
@dataclass
class CameraConfig:
    source: str = "file"            # file | device | rtsp | hik
    device_index: int = 0
    rtsp: str = ""
    fallback_file: str = "参考视频.mp4"
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    lock_exposure: bool = True
    exposure: float = -6.0
    lock_white_balance: bool = True
    mono: bool = False              # True=黑白/灰度识别；False=现有彩色方案
    # ---- 多相机 ----
    id: str = "CAM1"                # 工位内唯一；同时对应 CalibrationView.camera_id
    name: str = "主视角"
    enabled: bool = True
    required: bool = True           # 必需视角：开件/判定/录像失败要报警
    role: str = "primary"           # primary | detail | overview
    backend: str = "auto"           # auto | dshow | msmf（多 USB 建议 dshow）
    fourcc: str = ""                # "" | MJPG | YUY2；多路 1080p 建议 MJPG
    buffer_size: int = 1            # CAP_PROP_BUFFERSIZE，降低实时延迟
    # ---- 海康 USB3 Vision（source=hik，MVS SDK）----
    hik_serial: str = ""            # 相机序列号（同型号多台时唯一绑定）
    exposure_us: float = 8000.0     # 曝光时间，微秒（替代 OpenCV 的 -6 标度）
    gain_db: float = 0.0            # 增益 dB
    trigger_mode: str = "continuous"  # continuous | software | line0（硬触发）
    # 软件 RGB 配色增益（1.0=不调整）；用于修正白平衡偏色，仅海康源生效
    color_r_gain: float = 1.0
    color_g_gain: float = 1.0
    color_b_gain: float = 1.0
    # ---- 标记定位（ArUco/AprilTag，可选，默认关闭） ----
    intrinsics: str = ""            # camera.json；空=按 hfov_deg 近似
    hfov_deg: float = 60.0          # 近似内参用的水平视场角
    marker: dict = field(default_factory=dict)   # 见 docs/标记定位方案.md

    def resolved_source(self) -> Any:
        """返回可直接给 cv2.VideoCapture 的源；海康源返回序列号。"""
        if self.source == "device":
            return self.device_index
        if self.source == "rtsp" and self.rtsp:
            return self.rtsp
        if self.source == "hik":
            return str(self.hik_serial or "")
        return self.fallback_file


@dataclass
class TrackingConfig:
    scale: float = 0.5
    model: str = "similarity"       # similarity（4 自由度，实测更稳）| homography
    n_features: int = 260
    min_inliers: int = 16
    detect_scale: float = 0.5
    ransac_threshold: float = 2.5
    lost_patience: int = 3


@dataclass
class PolicyConfig:
    record_clip: bool = False
    clip_pre_s: float = 5.0
    clip_post_s: float = 5.0
    cycle_timeout_s: float = 120.0
    stop_line_on_ng: bool = False


@dataclass
class Station:
    id: str = "ST01"
    name: str = "电池包装配工位"
    line: str = "一线"
    segment: str = "装配段"
    camera: CameraConfig = field(default_factory=CameraConfig)
    cameras: list = field(default_factory=list)   # list[CameraConfig]；空=只用 camera
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    calibration_id: str = "CL01"
    recipe_id: str = "RP01"
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    schema: int = SCHEMA_VERSION

    # ---------------------------------------------------------- 多相机
    def camera_list(self) -> list:
        """启用/停用的全部相机；旧配置没有 cameras 时回退到 camera。"""
        cams = [c for c in (self.cameras or []) if isinstance(c, CameraConfig)]
        if not cams:
            cams = [self.camera]
        return cams

    def enabled_cameras(self) -> list:
        return [c for c in self.camera_list() if bool(c.enabled)]

    def camera_by_id(self, camera_id: str) -> CameraConfig | None:
        cid = str(camera_id or "").strip()
        for cam in self.camera_list():
            if str(cam.id) == cid:
                return cam
        return None

    def primary_camera(self) -> CameraConfig:
        cams = self.camera_list()
        for cam in cams:
            if bool(cam.enabled) and str(cam.role) == "primary":
                return cam
        for cam in cams:
            if bool(cam.enabled):
                return cam
        return cams[0]

    def primary_camera_id(self) -> str:
        return str(self.primary_camera().id)

    def sync_primary_camera(self) -> CameraConfig:
        """让旧字段 camera 始终指向主相机，兼容只读 station.camera 的代码。"""
        primary = self.primary_camera()
        self.camera = primary
        return primary


@dataclass
class GateRule:
    """工步解锁规则（何时开始评估该工步）。

    v2 语义：``mode`` 决定依赖谁；``after`` 是显式依赖的工步 id；
    ``fallback_s`` 从该工步开始等待解锁的时刻算，超时后按 ``on_fallback`` 处理。
    兼容 v1 的 at_start / any_prev_done / all_prev_done / prev_progress。
    """
    mode: str = "after_step"        # at_start | after_step | after_progress
                                    # | after_any_prev | after_all_prev | manual
    after: str = ""                 # after_step / after_progress 的依赖工步 id
    need: float = 0.6               # after_progress 的进度阈值
    fallback_s: float = 0.0         # 等待解锁的兜底秒数；0=不兜底
    on_fallback: str = "unlock"     # unlock | block


# 兼容旧名字（外部代码/工具仍可能 import UnlockRule）
UnlockRule = GateRule


@dataclass
class CompleteRule:
    """工步完成判定：唯一完成判据。

    mode: coverage（覆盖率）| ratio（比例）| count_changed（状态翻转个数）| threshold
    need: 对应阈值；count_changed 时是“需要翻转的个数”。
    检测器内部的 cover_need / min_marked_ratio 会在启动时由这里注入，
    避免同一个门槛在两个地方各写一份。
    """
    mode: str = "coverage"          # coverage | ratio | count_changed | threshold
    need: float = 0.85


@dataclass
class ToleranceRule:
    """工步容差：超时未完成时允许后续工步继续，并在指定范围内保留补做机会。

    - ``grace_s``：在 ``timeout_s`` 之后额外等待的秒数（0=到点立即放行）。
    - ``keep_until``：补做截止工步 id；该工步完成前，本步仍可继续补做。
      空字符串表示本轮结束前都可补做。
    - ``on_expire``：``continue``=放行后续并保留补做窗口；``block``=继续阻塞。
    """
    enabled: bool = False
    grace_s: float = 0.0
    keep_until: str = ""
    on_expire: str = "continue"      # continue | block


@dataclass
class StepDef:
    id: str = "s1"
    name: str = "工步"
    action: str = ""                 # 纯动作名（不含“步骤N”）；界面按顺序渲染序号
    phase: str = ""                  # 准备 / 装配 / 检验 / 清洁（仅分组统计）
    enabled: bool = True
    required: bool = True
    detector: str = "weld_mark"
    roi_refs: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    gate: GateRule = field(default_factory=GateRule)
    complete: CompleteRule = field(default_factory=CompleteRule)
    tolerance: ToleranceRule = field(default_factory=ToleranceRule)
    timeout_s: float = 120.0
    # ---- 多视角 ----
    views: list = field(default_factory=list)   # 相机 id；空=工位主相机
    fusion: str = "primary"                     # FUSION_MODES
    quorum: int = 1                             # fusion=quorum 时生效

    def step_key(self) -> str:
        return DETECTOR_STEP_KEY.get(self.detector, self.detector)

    def action_name(self) -> str:
        return self.action or strip_step_prefix(self.name)

    def display_name(self, seq: int) -> str:
        return f"步骤{seq} {self.action_name()}".strip()


@dataclass
class RuntimeConfig:
    strict: bool = False
    warmup_frames: int = 12
    stride: int = 1
    out_scale: float = 1.0
    vac_start_ratio: float = 0.9
    weld_unlock_fallback_s: float = 0.0


@dataclass
class Recipe:
    id: str = "RP01"
    name: str = "电池包装配标准工序"
    version: str = "1.0"
    revision: int = 1
    status: str = "active"           # draft | active | archived
    tags: list = field(default_factory=list)
    description: str = ""
    updated_at: str = ""
    station_ids: list = field(default_factory=lambda: ["ST01"])
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    steps: list = field(default_factory=list)
    schema: int = SCHEMA_VERSION

    def step_by_key(self, key: str) -> StepDef | None:
        for s in self.steps:
            if s.step_key() == key:
                return s
        return None

    def step_by_id(self, sid: str) -> StepDef | None:
        for s in self.steps:
            if s.id == sid:
                return s
        return None

    def detector_params(self) -> dict:
        """{"corner_shim": {...}} —— 直接喂给 ScopePipeline（单实例兼容路径）。"""
        return {s.detector: dict(s.params) for s in self.steps if s.enabled}


@dataclass(frozen=True)
class StepPlan:
    """启动时由配方编译出的不可变执行计划。

    ``seq`` 是数组下标 + 1；运行时所有状态、报警、显示都按 ``id`` 索引，
    不再使用“检测器 -> 固定工序枚举”的映射，因此调顺序和多实例都不会串。
    """
    id: str
    seq: int
    name: str
    action: str
    detector: str
    enabled: bool
    required: bool
    roi_refs: tuple
    params: dict
    gate: GateRule
    complete: CompleteRule
    tolerance: ToleranceRule
    timeout_s: float
    phase: str = ""
    views: tuple = ()
    fusion: str = "primary"
    quorum: int = 1

    def display_name(self) -> str:
        return f"步骤{self.seq} {self.action or self.name}".strip()


def compile_plan(recipe: Recipe) -> list[StepPlan]:
    """把配方数组顺序编译成执行计划；数组顺序就是执行顺序。"""
    steps = list(recipe.steps or [])
    out: list[StepPlan] = []
    for i, st in enumerate(steps):
        gate = st.gate or GateRule()
        mode = normalize_gate_mode(gate.mode)
        after = str(gate.after or "")
        if mode in ("after_step", "after_progress") and not after and i > 0:
            after = steps[i - 1].id
        complete = st.complete or CompleteRule()
        tol = st.tolerance or ToleranceRule()
        out.append(StepPlan(
            id=str(st.id),
            seq=i + 1,
            name=str(st.name or st.action_name()),
            action=str(st.action_name()),
            detector=str(st.detector),
            enabled=bool(st.enabled),
            required=bool(st.required),
            roi_refs=tuple(st.roi_refs or ()),
            params=dict(st.params or {}),
            gate=GateRule(mode=mode, after=after, need=float(gate.need),
                          fallback_s=float(gate.fallback_s),
                          on_fallback=str(gate.on_fallback or "unlock")),
            complete=CompleteRule(mode=str(complete.mode or "coverage"),
                                  need=float(complete.need)),
            tolerance=ToleranceRule(enabled=bool(tol.enabled),
                                    grace_s=float(tol.grace_s),
                                    keep_until=str(tol.keep_until or ""),
                                    on_expire=str(tol.on_expire or "continue")),
            timeout_s=float(st.timeout_s),
            phase=str(st.phase or ""),
            views=tuple(st.views or ()),
            fusion=str(st.fusion or "primary"),
            quorum=max(1, int(st.quorum or 1)),
        ))
    return out


@dataclass
class RoiQuad:
    name: str
    quad: list                       # 4x2，参考帧像素坐标
    extra: dict = field(default_factory=dict)


@dataclass
class RoiGroup:
    name: str
    kind: str = "zones"              # plane | zones | bands | grid | custom
    rois: list = field(default_factory=list)
    grid: dict = field(default_factory=dict)
    # 新增视角时从其他视角整组复制来的 ROI；非空表示“坐标还没按本视角重画”
    copied_from: str = ""

    def __post_init__(self) -> None:
        self.copied_from = str(self.copied_from or "")

    def __len__(self) -> int:
        return len(self.rois)


@dataclass
class CalibrationView:
    """单个视角的标定子结构。

    同名 ROI 组在不同视角各存一份四边形；坐标只在本视角参考帧内有效。
    ``camera_id`` 对应 ``CameraConfig.id``。
    """
    camera_id: str = "CAM1"
    name: str = ""
    source_video: str = ""
    reference_time: float = 0.0
    reference_image: str = ""       # 实时相机抓拍参考帧（优先于 source_video）
    frame_size: tuple = (1920, 1080)
    rectified_size: tuple = (1300, 430)
    groups: list = field(default_factory=list)
    note: str = ""
    schema: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.camera_id = str(self.camera_id or "CAM1").strip() or "CAM1"
        self.name = str(self.name or "")
        self.source_video = str(self.source_video or "")
        self.reference_image = str(self.reference_image or "")
        self.reference_time = float(self.reference_time or 0.0)
        fs = tuple(self.frame_size or (1920, 1080))
        rs = tuple(self.rectified_size or (1300, 430))
        self.frame_size = (int(fs[0]), int(fs[1]))
        self.rectified_size = (int(rs[0]), int(rs[1]))

    # ---------------------------------------------------------- 组查询
    def group(self, name: str) -> RoiGroup | None:
        for g in self.groups:
            if g.name == name:
                return g
        return None

    def group_names(self) -> list:
        return [g.name for g in self.groups]

    def kinds(self) -> set:
        return {g.kind for g in self.groups}

    def info(self) -> str:
        n = sum(len(g.rois) for g in self.groups)
        return (f"视角 {self.camera_id}：{len(self.groups)} 组 / {n} 个 ROI，"
                f"参考帧 {self.reference_time:.1f}s，矫正图 "
                f"{self.rectified_size[0]}x{self.rectified_size[1]}")

    # ------------------------------------------------- 与旧 roi.json 互转
    def to_roi_dict(self) -> dict:
        """转成 scope/roi.py 的 RoiConfig 能直接吃的老格式。"""
        main = self.group("main_board")
        corners = self.group("corners")
        edges = self.group("long_edges")
        stickers = self.group("long_sticker")
        rings = self.group("weld_rings")
        surface = self.group("vacuum_surface")
        keepout = self.group("vacuum_keepout")
        grid = dict(rings.grid) if rings else {"rows": 4, "cols": 13}
        return {
            "video": self.source_video,
            "reference_time": float(self.reference_time),
            "frame_size": [int(self.frame_size[0]), int(self.frame_size[1])],
            "note": self.note,
            "rectified_size": [int(self.rectified_size[0]), int(self.rectified_size[1])],
            "roi_main_board": {"quad": [[float(x), float(y)]
                                        for x, y in main.rois[0].quad]} if main and main.rois else {"quad": []},
            "roi_corners": [{"name": r.name, "quad": r.quad} for r in (corners.rois if corners else [])],
            "roi_long_edges": [{"name": r.name, "quad": r.quad} for r in (edges.rois if edges else [])],
            "roi_long_sticker": [{"name": r.name, "quad": r.quad}
                                 for r in (stickers.rois if stickers else [])],
            "roi_weld_rings": [
                {"row": int(r.extra.get("row", 0)), "col": int(r.extra.get("col", 0)),
                 "quad": r.quad,
                 "center": list(r.extra.get("center", [0, 0])),
                 "synthesized": bool(r.extra.get("synthesized", False))}
                for r in (rings.rois if rings else [])
            ],
            "roi_vacuum_surface": [
                {"name": r.name, "quad": r.quad}
                for r in (surface.rois if surface else [])
            ],
            "roi_vacuum_keepout": [
                {"name": r.name, "quad": r.quad}
                for r in (keepout.rois if keepout else [])
            ],
            "grid": {"rows": int(grid.get("rows", 4)), "cols": int(grid.get("cols", 13))},
        }

    @classmethod
    def from_roi_dict(cls, data: dict, camera_id: str = "CAM1",
                      name: str = "主视角") -> "CalibrationView":
        data = data or {}
        fs = tuple(data.get("frame_size", (1920, 1080)))
        rs = tuple(data.get("rectified_size", (1300, 430)))
        return cls(
            camera_id=camera_id, name=name,
            source_video=str(data.get("video", "") or ""),
            reference_time=float(data.get("reference_time", 0.0) or 0.0),
            frame_size=(int(fs[0]), int(fs[1])),
            rectified_size=(int(rs[0]), int(rs[1])),
            groups=_groups_from_roi_dict(data),
            note=str(data.get("note", "") or ""),
        )


def _groups_from_roi_dict(data: dict) -> list:
    """旧 roi.json 结构 -> RoiGroup 列表（CalibrationView 内部用）。"""
    data = data or {}
    groups: list = []
    board = (data.get("roi_main_board") or {}).get("quad")
    if board:
        groups.append(RoiGroup("main_board", "plane", [RoiQuad("工件平面", board)]))
    corners = [RoiQuad(c.get("name", f"角{i}"), c["quad"])
               for i, c in enumerate(data.get("roi_corners", []) or [])]
    if corners:
        groups.append(RoiGroup("corners", "zones", corners))
    edges = [RoiQuad(e.get("name", f"长边{i}"), e["quad"])
             for i, e in enumerate(data.get("roi_long_edges", []) or [])]
    if edges:
        groups.append(RoiGroup("long_edges", "bands", edges))
    stickers = [RoiQuad(e.get("name", f"长边{i}"), e["quad"])
                for i, e in enumerate(data.get("roi_long_sticker", []) or [])]
    if stickers:
        groups.append(RoiGroup("long_sticker", "bands", stickers))
    rings = []
    for r in data.get("roi_weld_rings", []) or []:
        rings.append(RoiQuad(f"R{r.get('row', 0)}C{r.get('col', 0)}", r["quad"],
                             {"row": int(r.get("row", 0)), "col": int(r.get("col", 0)),
                              "center": r.get("center", [0, 0]),
                              "synthesized": bool(r.get("synthesized", False))}))
    if rings:
        groups.append(RoiGroup("weld_rings", "grid", rings, dict(data.get("grid", {}))))
    return groups


@dataclass(init=False)
class Calibration:
    """一个标定文件，内含多个视角子标定。

    同一个标定文件里，``views`` 按 ``camera_id`` 索引；每个视角各有自己的
    参考帧/ROI 四边形/矫正尺寸。组名相同表示同一逻辑部位，几何可以不同。

    兼容：仍接受旧的顶层 ``groups/frame_size/reference_time/source_video``
    构造参数，并自动转成一个 CAM1 视角；只读这些属性的旧代码通过下面的
    兼容属性继续工作（默认主视角）。
    """
    id: str
    name: str
    views: list
    schema: int

    def __init__(self, id: str = "CL01", name: str = "默认标定",
                 views: list | None = None, schema: int = SCHEMA_VERSION,
                 *, source_video: str | None = None,
                 reference_time: float | None = None,
                 frame_size: tuple | None = None,
                 rectified_size: tuple | None = None,
                 groups: list | None = None,
                 note: str | None = None) -> None:
        self.id = str(id or "CL01")
        self.name = str(name or "默认标定")
        self.views = list(views or [])
        self.schema = int(schema or SCHEMA_VERSION)
        legacy_given = any(v is not None for v in (
            source_video, reference_time, frame_size, rectified_size, groups, note))
        if not self.views and legacy_given:
            self.views = [CalibrationView(
                camera_id="CAM1", name="主视角",
                source_video=str(source_video or ""),
                reference_time=float(reference_time or 0.0),
                frame_size=tuple(frame_size or (1920, 1080)),
                rectified_size=tuple(rectified_size or (1300, 430)),
                groups=list(groups or []),
                note=str(note or ""),
            )]
        if not self.views:
            self.views = [CalibrationView(camera_id="CAM1", name="主视角")]

    # ---------------------------------------------------------- 视角查询
    def view_ids(self) -> list:
        return [str(v.camera_id) for v in self.views]

    def view(self, camera_id: str | None = None) -> CalibrationView | None:
        if not self.views:
            return None
        cid = str(camera_id or "").strip()
        if not cid:
            return self.views[0]
        for v in self.views:
            if str(v.camera_id) == cid:
                return v
        return None

    def primary_view(self) -> CalibrationView:
        if not self.views:
            self.views = [CalibrationView(camera_id="CAM1", name="主视角")]
        return self.views[0]

    def add_view(self, camera_id: str, name: str = "",
                 copy_from: str | None = None) -> CalibrationView:
        cid = str(camera_id or "").strip() or f"CAM{len(self.views) + 1}"
        existing = self.view(cid)
        if existing is not None:
            return existing
        if copy_from:
            src = self.view(copy_from)
            if src is not None:
                v = copy.deepcopy(src)
                v.camera_id = cid
                v.name = str(name or f"视角 {cid}")
                for group in v.groups:
                    group.copied_from = str(src.camera_id)
                self.views.append(v)
                return v
        primary = self.primary_view()
        v = CalibrationView(camera_id=cid, name=str(name or f"视角 {cid}"),
                            groups=copy.deepcopy(primary.groups),
                            frame_size=tuple(primary.frame_size),
                            rectified_size=tuple(primary.rectified_size))
        for group in v.groups:
            group.copied_from = str(primary.camera_id)
        self.views.append(v)
        return v

    def duplicate_view(self, source_id: str, camera_id: str,
                       name: str = "") -> CalibrationView:
        return self.add_view(camera_id, name=name, copy_from=source_id)

    def remove_view(self, camera_id: str) -> bool:
        cid = str(camera_id or "").strip()
        if len(self.views) <= 1:
            return False
        for i, v in enumerate(self.views):
            if str(v.camera_id) == cid:
                del self.views[i]
                return True
        return False

    # ---------------------------------------------------------- 兼容主视角
    @property
    def groups(self) -> list:
        return self.primary_view().groups

    @groups.setter
    def groups(self, value) -> None:
        self.primary_view().groups = list(value or [])

    @property
    def source_video(self) -> str:
        return self.primary_view().source_video

    @source_video.setter
    def source_video(self, value) -> None:
        self.primary_view().source_video = str(value or "")

    @property
    def reference_time(self) -> float:
        return float(self.primary_view().reference_time)

    @reference_time.setter
    def reference_time(self, value) -> None:
        self.primary_view().reference_time = float(value or 0.0)

    @property
    def frame_size(self) -> tuple:
        return tuple(self.primary_view().frame_size)

    @frame_size.setter
    def frame_size(self, value) -> None:
        fs = tuple(value or (1920, 1080))
        self.primary_view().frame_size = (int(fs[0]), int(fs[1]))

    @property
    def rectified_size(self) -> tuple:
        return tuple(self.primary_view().rectified_size)

    @rectified_size.setter
    def rectified_size(self, value) -> None:
        rs = tuple(value or (1300, 430))
        self.primary_view().rectified_size = (int(rs[0]), int(rs[1]))

    @property
    def note(self) -> str:
        return self.primary_view().note

    @note.setter
    def note(self, value) -> None:
        self.primary_view().note = str(value or "")

    # ---------------------------------------------------------- 组查询（主视角）
    def group(self, name: str, camera_id: str | None = None) -> RoiGroup | None:
        v = self.view(camera_id)
        return v.group(name) if v is not None else None

    def group_names(self, camera_id: str | None = None) -> list:
        v = self.view(camera_id)
        return v.group_names() if v is not None else []

    def kinds(self, camera_id: str | None = None) -> set:
        v = self.view(camera_id)
        return v.kinds() if v is not None else set()

    def info(self) -> str:
        if len(self.views) == 1:
            v = self.views[0]
            n = sum(len(g.rois) for g in v.groups)
            return (f"标定 {self.id}：{len(v.groups)} 组 / {n} 个 ROI，"
                    f"参考帧 {v.reference_time:.1f}s，矫正图 "
                    f"{v.rectified_size[0]}x{v.rectified_size[1]}")
        parts = [v.info() for v in self.views]
        return f"标定 {self.id}：{len(self.views)} 视角（" + "；".join(parts) + "）"

    # ------------------------------------------------- 与旧 roi.json 互转
    def to_roi_dict(self, camera_id: str | None = None) -> dict:
        v = self.view(camera_id)
        if v is None:
            raise KeyError(f"标定 {self.id} 没有视角 {camera_id!r}")
        return v.to_roi_dict()

    @classmethod
    def from_roi_dict(cls, data: dict, calib_id: str = "CL01",
                      name: str = "默认标定") -> "Calibration":
        """由旧 roi.json 结构构造单视角标定。"""
        return cls(id=calib_id, name=name,
                   views=[CalibrationView.from_roi_dict(data, "CAM1", "主视角")])


# --------------------------------------------------------------------- 校验
@dataclass
class Issue:
    level: str          # error | warn
    message: str
    where: str = ""

    def __str__(self) -> str:
        tag = "错误" if self.level == "error" else "警告"
        return f"[{tag}] {self.message}" + (f"（{self.where}）" if self.where else "")


def coerce_params(detector: str, params: dict) -> tuple[dict, list[Issue]]:
    """按规格过滤并转换参数；未知键丢弃，越界值夹紧并给出警告。

    这样即使配置文件被手改坏，也不会把异常值传给检测器。
    """
    specs = {p["key"]: p for p in param_specs(detector)}
    out: dict[str, Any] = {}
    issues: list[Issue] = []
    for key, val in (params or {}).items():
        spec = specs.get(key)
        if spec is None:
            issues.append(Issue("warn", f"检测器 {detector} 不认识参数 {key}，已忽略", detector))
            continue
        kind = spec["kind"]
        try:
            if kind == "pair":
                seq = list(val)
                if len(seq) != 2:
                    raise ValueError("需要两个值")
                val = (float(seq[0]), float(seq[1]))
            elif kind == "int":
                val = int(round(float(val)))
            elif kind in ("choice", "str"):
                val = str(val)
                choices = [str(c) for c in (spec.get("choices") or [])]
                if choices and val not in choices:
                    issues.append(Issue("warn", f"参数 {key} 取值 {val!r} 不在可选范围，已用默认值",
                                        detector))
                    continue
            else:
                val = float(val)
        except (TypeError, ValueError):
            issues.append(Issue("warn", f"参数 {key} 取值非法（{val!r}），已用默认值",
                                detector))
            continue
        if kind in ("int", "float"):
            lo, hi = spec.get("lo"), spec.get("hi")
            if lo is not None and val < lo:
                val = lo
            if hi is not None and val > hi:
                val = hi
        out[key] = val
    return out, issues


def ctor_kwargs(cls_or_func, params: dict) -> dict:
    """只保留目标构造函数真正接受的参数，避免配置里多写的键导致 TypeError。"""
    try:
        names = set(inspect.signature(cls_or_func).parameters)
    except (TypeError, ValueError):
        return dict(params)
    names -= {"self"}
    return {k: v for k, v in (params or {}).items() if k in names}


# --------------------------------------------------------------------- 多视角辅助
def step_view_ids(step: "StepDef", calib: Calibration | None = None,
                  primary_view_id: str = "") -> list:
    """工步实际使用的相机 id。

    显式 ``step.views`` 优先；为空时用工位主相机（预检与运行时同一规则）；
    没有工位上下文时退回标定第一视角。
    """
    views = [str(v).strip() for v in (getattr(step, "views", None) or [])
             if str(v).strip()]
    if views:
        return views
    primary = str(primary_view_id or "").strip()
    if primary:
        return [primary]
    if calib is not None:
        return [str(calib.primary_view().camera_id)]
    return []


def group_item_keys(group: RoiGroup | None) -> list:
    """一个 ROI 组内用于跨视角对应的 item key。"""
    if group is None:
        return []
    keys: list = []
    for i, roi in enumerate(group.rois or []):
        extra = getattr(roi, "extra", {}) or {}
        if group.kind == "grid" or "row" in extra or "col" in extra:
            key = f"R{int(extra.get('row', 0))}C{int(extra.get('col', 0))}"
        else:
            key = str(getattr(roi, "name", "") or f"item{i}")
        keys.append(key)
    return keys


def step_item_keys(step: "StepDef", calib: Calibration | None,
                   camera_id: str | None = None) -> set:
    """工步在某个视角下能看到的 item key 集合（含 ROI 组名前缀）。"""
    if calib is None:
        return set()
    view = calib.view(camera_id)
    if view is None:
        return set()
    out: set = set()
    params = getattr(step, "params", {}) or {}
    probe = str(params.get("probe_mode", "rings") or "rings")
    try:
        zone_mode = int(params.get("zone_mode", 1) or 0)
    except (TypeError, ValueError):
        zone_mode = 0
    if str(step.detector) == "dust_coverage" and probe != "rings" and zone_mode:
        # zone 模式没有标定里的 item 列表，按 detector 的合成网格生成 Z#C#。
        try:
            rows = max(1, int(params.get("zone_rows", 3) or 1))
            cols = max(1, int(params.get("zone_cols", 8) or 1))
        except (TypeError, ValueError):
            rows, cols = 3, 8
        for ref in (step.roi_refs or ["vacuum_surface"]):
            for r in range(rows):
                for c in range(cols):
                    out.add(f"{ref}:Z{r}C{c}")
        return out
    for ref in (step.roi_refs or []):
        group = view.group(ref)
        for key in group_item_keys(group):
            out.add(f"{ref}:{key}")
    return out


def _legacy_dust_heatmap(step: "StepDef") -> bool:
    """dust_coverage 是否处于没有稳定 item 身份的旧热图模式。"""
    if str(step.detector) != "dust_coverage":
        return False
    probe = str((step.params or {}).get("probe_mode", "rings") or "rings")
    try:
        zone = int((step.params or {}).get("zone_mode", 1) or 0)
    except (TypeError, ValueError):
        zone = 0
    return probe != "rings" and not zone


def _quad_problem(quad) -> str:
    """返回 quad 的问题描述；合法（4 个有限坐标点）返回空串。"""
    try:
        points = list(quad or [])
    except TypeError:
        return "不是点集"
    if len(points) != 4:
        return f"需要 4 个点，实际 {len(points)} 个"
    for point in points:
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            return "点坐标不是 [x, y]"
        if not (math.isfinite(x) and math.isfinite(y)):
            return "坐标不是有限数"
    return ""


def validate_recipe(recipe: Recipe, calib: Calibration | None,
                    primary_view_id: str = "") -> list[Issue]:
    """配方 + 标定的静态校验：顺序依赖、允许延后完成、检测区域、参数、超时。"""
    issues: list[Issue] = []
    if not recipe.steps:
        issues.append(Issue("error", "配方里没有任何工步", recipe.id))
    if calib is not None and not any(
            g.rois for v in calib.views for g in v.groups):
        issues.append(Issue(
            "error", f"标定 {calib.id} 里没有任何检测区域；"
                     f"当前配置可能是自动生成的默认空配置，"
                     f"请载入生产工作区或先在配置台画好检测区域",
            calib.id))
        return issues
    ids = [s.id for s in recipe.steps]
    if len(ids) != len(set(ids)):
        issues.append(Issue("error", "有两个工步使用了相同的内部编号", recipe.name))
    index = {s.id: i for i, s in enumerate(recipe.steps)}
    seen_detectors: dict[str, str] = {}
    warned_copied: set[tuple[str, str]] = set()
    for i, st in enumerate(recipe.steps):
        where = st.display_name(i + 1)
        if st.detector not in DETECTOR_SPECS:
            issues.append(Issue("error", f"检测方式设置无效（{st.detector}）", where))
            continue
        if st.detector in seen_detectors:
            issues.append(Issue("warn", f"检测方式「{detector_label(st.detector)}」"
                                        f"在配方里出现多次"
                                        f"（{seen_detectors[st.detector]} / {where}），"
                                        f"同一相机内会共用同一份检测结果", where))
        seen_detectors.setdefault(st.detector, where)
        # ---- 多视角：视角存在性 / ROI / item 对应 ----
        fusion = str(getattr(st, "fusion", "primary") or "primary")
        if fusion not in FUSION_MODES:
            issues.append(Issue("error", "多相机判定方式设置无效", where))
            fusion = "primary"
        try:
            quorum = max(1, int(getattr(st, "quorum", 1) or 1))
        except (TypeError, ValueError):
            quorum = 1
        views = step_view_ids(st, calib, primary_view_id)
        view_objs: list = []
        if calib is not None and views:
            for vid in views:
                cv = calib.view(vid)
                if cv is None:
                    issues.append(Issue(
                        "error", f"相机 {vid} 还没有标定（标定 {calib.id} 里找不到）",
                        where))
                else:
                    view_objs.append((vid, cv))
        need_kind = DETECTOR_ROI_KIND.get(st.detector)
        for vid, cv in view_objs:
            for ref in st.roi_refs:
                group = cv.group(ref)
                if group is None:
                    issues.append(Issue(
                        "error", f"相机 {vid} 的标定里没有检测区域组 {ref}", where))
                    continue
                if not group.rois:
                    issues.append(Issue(
                        "error", f"相机 {vid} 的检测区域组 {ref} 是空的（0 个检测区域）",
                        where))
                else:
                    for roi in group.rois:
                        problem = _quad_problem(roi.quad)
                        if problem:
                            issues.append(Issue(
                                "error",
                                f"相机 {vid} 的检测区域组 {ref} / "
                                f"{roi.name or '?'} 坐标无效：{problem}", where))
                if (getattr(group, "copied_from", "")
                        and (vid, ref) not in warned_copied):
                    warned_copied.add((vid, ref))
                    issues.append(Issue(
                        "warn",
                        f"相机 {vid} 的检测区域组 {ref} 继承自 {group.copied_from}，"
                        f"还没有按这台相机重画；检测可能偏位"
                        f"（确认后请在工位页点「检测区域已重画」）", where))
            if st.roi_refs and need_kind and need_kind not in cv.kinds():
                issues.append(Issue(
                    "warn", f"检测方式「{detector_label(st.detector)}」需要"
                            f"{_ROI_KIND_LABELS.get(need_kind, need_kind)}类型的检测区域，"
                            f"相机 {vid} 的标定里没有", where))
        # 工步级融合：各视角必须看到同一组 item，否则进度不可比
        if len(view_objs) > 1 and fusion in ("any", "all", "quorum"):
            sets = {vid: frozenset(step_item_keys(st, calib, vid))
                    for vid, _cv in view_objs}
            if len(set(sets.values())) > 1:
                detail = "、".join(f"{vid}:{len(s)}" for vid, s in sets.items())
                msg = (f"各相机的检测部位数量不一致（{detail}）；"
                       f"当前多相机判定规则可能永远无法完成，"
                       f"只看部分部位的相机请改用“按检测部位合并”")
                issues.append(Issue("error" if fusion == "all" else "warn", msg, where))
        if fusion == "quorum":
            if view_objs and quorum > len(view_objs):
                issues.append(Issue(
                    "error", f"至少通过数 {quorum} 超过参与判定的相机数量 {len(view_objs)}",
                    where))
        if fusion in ("items_any", "items_all"):
            if _legacy_dust_heatmap(st):
                issues.append(Issue(
                    "error", "当前吸尘检测使用的旧版覆盖图没有固定的检测部位编号，"
                             "不能按检测部位合并；请改用环/分区模式",
                    where))
            union: set = set()
            for vid, _cv in view_objs:
                union |= step_item_keys(st, calib, vid)
            if view_objs and not union:
                issues.append(Issue(
                    "error", "当前合并方式需要对应的检测部位，但标定里没有可用的", where))
            if (view_objs and str(st.complete.mode) == "count_changed"
                    and float(st.complete.need) > len(union)):
                issues.append(Issue(
                    "error", f"需要变化的目标数量 {st.complete.need:g} 超过各相机"
                             f"检测部位总数 {len(union)}，永远无法完成", where))
        _, pissues = coerce_params(st.detector, st.params)
        issues.extend(Issue(x.level, x.message, where) for x in pissues)
        for p in param_specs(st.detector):
            if p["key"] not in st.params:
                issues.append(Issue("warn", f"检测参数「{p.get('label', p['key'])}」"
                                            f"未填写，将使用默认值 {p['default']}", where))
        # ---- 焊环：容易把“防误标”门控调穿的组合 ----
        if st.detector == "weld_mark":
            p = st.params or {}
            try:
                preink = str(p.get("preink_mode", "off") or "off")
                if preink != "off":
                    issues.append(Issue(
                        "warn", "已启用“预画线处理”：开始检查前已经存在的画线也会被检查；"
                                "若选了自动接受会直接算完成，请工艺/质量确认",
                        where))
                if (int(p.get("require_contact", 1)) == 0
                        and int(p.get("order_gate", 1)) == 0):
                    issues.append(Issue(
                        "warn", "接触确认和顺序门控都被关闭：没有这两层保护时，"
                                "几秒内可能把大量焊环误判为已画，建议至少保留一项",
                        where))
                if int(p.get("persist_frames", 5)) < 3:
                    issues.append(Issue(
                        "warn", "持续确认帧数少于 3：证据太短，移动中的笔尖容易误判",
                        where))
                if float(p.get("abs_min", 0.028)) < 0.015:
                    issues.append(Issue(
                        "warn", "画线占比下限过低（低于 0.015）："
                                "容易把反光或印刷暗记当成笔迹",
                        where))
                if (int(p.get("order_gate", 1)) == 1
                        and float(p.get("candidate_fresh_s", 2.0)) < 1.0):
                    issues.append(Issue(
                        "warn", "候选有效期短于 1 秒：工人动作稍慢或回头补做时，"
                                "容易漏掉真实画线",
                        where))
                if (p.get("confirm") is not None
                        and int(p.get("confirm")) != 10):
                    issues.append(Issue(
                        "warn", "“连续确认次数”是旧版兼容参数，当前版本不再使用；"
                                "请调整“持续确认帧数 / 静默时长 / 复核时长”",
                        where))
            except (TypeError, ValueError):
                pass
        # ---- 顺序/解锁 ----
        mode = normalize_gate_mode(st.gate.mode)
        if mode not in GATE_MODES:
            issues.append(Issue("error", "开始条件设置无效", where))
        if mode == "manual":
            issues.append(Issue("warn", "开始条件设为“人工确认后开始”，"
                                        "但主界面暂未提供人工放行入口", where))
        if mode in ("after_step", "after_progress"):
            after = str(st.gate.after or "")
            if not after:
                if i > 0:
                    issues.append(Issue("warn", "没有指定等待哪一步，运行时按上一步处理", where))
            elif after == st.id:
                issues.append(Issue("error", "开始条件等待的是本步自己", where))
            elif after not in index:
                issues.append(Issue("error", f"开始条件等待的工步 {after} 不存在", where))
            elif index[after] >= i:
                issues.append(Issue("error", f"开始条件等待的是后面的工步 {after}；"
                                             f"严格顺序下只能等待前面的工步", where))
            elif not recipe.steps[index[after]].enabled:
                issues.append(Issue("warn", f"等待的工步 {after} 已停用，"
                                            f"运行时会当作已经完成", where))
            elif not recipe.steps[index[after]].required:
                issues.append(Issue("warn", f"等待的工步 {after} 不是必须完成的步骤；"
                                            f"它没完成时本步会一直等待", where))
        if i == 0 and mode != "at_start":
            issues.append(Issue("warn", "第一步不是“一开始就检查”，"
                                        "可能一开始就处于等待状态", where))
        if i > 0 and mode == "at_start":
            issues.append(Issue("warn", "不是第一步，却设为“一开始就检查”，"
                                        "会与前面的工步同时进行", where))
        if i > 0 and float(st.gate.fallback_s) > 0 and mode != "at_start":
            issues.append(Issue("warn", f"等待超时设为 {st.gate.fallback_s:.0f} 秒，"
                                        f"到时会跳过等待直接继续；"
                                        f"只想允许延后完成请使用“允许延后完成”", where))
        # ---- 容差 ----
        tol = st.tolerance or ToleranceRule()
        if tol.enabled:
            if float(st.timeout_s) <= 0:
                issues.append(Issue("warn", "允许延后完成但本步限时为 0，"
                                            "本步一激活就会立即放行", where))
            if float(tol.grace_s) < 0:
                issues.append(Issue("error", "宽限时间不能为负数", where))
            if tol.keep_until:
                if tol.keep_until not in index:
                    issues.append(Issue("error", f"最晚补做到的工步 {tol.keep_until} 不存在",
                                        where))
                elif index[tol.keep_until] < i:
                    issues.append(Issue("error", "最晚补做到的工步在本步之前，"
                                                 "永远不会生效", where))
            if tol.on_expire not in ("continue", "block"):
                issues.append(Issue("warn", "到期后处理方式设置无效，"
                                            "按“允许后续继续”处理", where))
            if tol.on_expire == "block" and not st.required:
                issues.append(Issue("warn", "不是必须完成的工步，到期后却设为继续等待，"
                                            "建议改为允许后续继续", where))
        elif float(tol.grace_s) > 0 or tol.keep_until:
            issues.append(Issue("warn", "未启用“允许延后完成”，"
                                        "宽限时间和最晚补做到的设置不会生效", where))
        # ---- 完成判据 ----
        if st.complete.mode in ("coverage", "ratio") and not (0.0 < float(st.complete.need) <= 1.0):
            issues.append(Issue("warn", "完成条件中的比例值应在 0 到 1 之间（不含 0）", where))
        if st.complete.mode == "count_changed" and float(st.complete.need) < 1:
            issues.append(Issue("warn", "按“发生变化的目标数”判定时，"
                                        "判定值应为需要变化的目标个数（至少 1）", where))
    # 依赖成环（显式 after 链）；同一个环只报一次
    reported_cycles: set[frozenset] = set()
    for start in recipe.steps:
        seen: set[str] = set()
        cur = start
        while cur is not None:
            mode = normalize_gate_mode(cur.gate.mode)
            if mode not in ("after_step", "after_progress") or not cur.gate.after:
                break
            if cur.id in seen:
                cycle = frozenset(seen | {cur.id})
                if cycle not in reported_cycles:
                    reported_cycles.add(cycle)
                    names = " → ".join(s.action_name() for s in recipe.steps
                                       if s.id in cycle)
                    issues.append(Issue("error", f"工步的开始条件互相等待，"
                                                 f"形成死循环：{names}",
                                        start.display_name(1)))
                break
            seen.add(cur.id)
            cur = recipe.step_by_id(cur.gate.after)
    if recipe.runtime.strict and any(not s.required for s in recipe.steps):
        issues.append(Issue("warn", "严格顺序模式下存在“不必须完成”的工步，"
                                        "它们不会阻塞后面的工步",
                            recipe.name))
    return issues


def validate_station(station: Station, calib: Calibration | None,
                     recipe: Recipe | None) -> list[Issue]:
    issues: list[Issue] = []
    if calib is None:
        issues.append(Issue("error", f"工位引用的标定 {station.calibration_id} 不存在", station.id))
    if recipe is None:
        issues.append(Issue("error", f"工位引用的配方 {station.recipe_id} 不存在", station.id))
    if recipe is not None and station.policy.cycle_timeout_s > 0:
        limit = station.policy.cycle_timeout_s
        for st in recipe.steps:
            if st.enabled and float(st.timeout_s) > limit:
                issues.append(Issue("warn",
                                    f"工步超时 {st.timeout_s:.0f}s 大于节拍上限 "
                                    f"{limit:.0f}s", st.name or st.id))

    # ---- 多相机：id/源/设备/标定视角 ----
    cams = station.camera_list()
    cam_ids = [str(c.id or "").strip() for c in cams]
    if any(not cid for cid in cam_ids):
        issues.append(Issue("error", "存在没有相机 id 的视角配置", station.id))
    if len(cam_ids) != len(set(cam_ids)):
        issues.append(Issue("error", f"相机 id 重复：{'、'.join(cam_ids)}", station.id))
    if not station.enabled_cameras():
        issues.append(Issue("error", "工位没有任何启用的相机", station.id))
    primary = station.primary_camera()
    if not bool(primary.enabled):
        issues.append(Issue("error", f"主相机 {primary.id} 被停用", station.id))
    calib_empty = bool(calib is not None and not any(
        g.rois for v in calib.views for g in v.groups))
    if calib is not None:
        try:
            calib_primary = str(calib.primary_view().camera_id)
        except Exception:
            calib_primary = ""
        if calib_primary and calib_primary != str(primary.id):
            issues.append(Issue(
                "warn", f"标定 {calib.id} 的第一个视角是 {calib_primary}，"
                        f"工位主相机是 {primary.id}；未显式写 views 的工步"
                        f"按工位主相机 {primary.id} 运行（预检与运行时一致）。"
                        f"views[0] 只影响配置台默认打开的视角，"
                        f"建议仍把主视角放在 views[0]。",
                station.id))
    dev_indices: dict[int, str] = {}
    hik_serials: dict[str, str] = {}
    for cam in cams:
        if not bool(cam.enabled):
            continue
        cid = str(cam.id)
        if cam.source == "rtsp" and not str(cam.rtsp or "").strip():
            issues.append(Issue("error", f"相机 {cid} 选了 RTSP 但没填地址", station.id))
        if cam.source == "hik":
            serial = str(cam.hik_serial or "").strip()
            if not serial:
                issues.append(Issue(
                    "error", f"相机 {cid} 选了海康相机但没填序列号；"
                             f"请在选源对话框或工位页扫描后选择", station.id))
            else:
                key = serial.lower()
                if key in hik_serials:
                    issues.append(Issue(
                        "error", f"相机 {hik_serials[key]} 与 {cid} 使用了同一个海康序列号 {serial}",
                        station.id))
                hik_serials[key] = cid
            if str(cam.trigger_mode or "continuous") not in ("continuous", "software", "line0"):
                issues.append(Issue(
                    "error", f"相机 {cid} 的海康触发方式设置无效；"
                             f"只能选连续采集、软件触发或硬触发", station.id))
        if cam.source == "device":
            try:
                idx = int(cam.device_index)
            except (TypeError, ValueError):
                idx = -1
                issues.append(Issue("error", f"相机 {cid} 的设备序号非法", station.id))
            if idx >= 0:
                if idx in dev_indices:
                    issues.append(Issue(
                        "error", f"相机 {dev_indices[idx]} 与 {cid} 使用了同一个设备序号 #{idx}",
                        station.id))
                dev_indices[idx] = cid
        if calib is not None:
            cv = calib.view(cid)
            if cv is None:
                issues.append(Issue(
                    "error", f"相机 {cid} 在标定 {calib.id} 里没有对应视角；"
                             f"请在标定中为这台相机添加视角", station.id))
            else:
                if int(cam.width) > 0 and int(cam.height) > 0:
                    want = (int(cam.width), int(cam.height))
                    if tuple(cv.frame_size) != want:
                        issues.append(Issue(
                            "warn", f"相机 {cid} 请求 {want[0]}x{want[1]}，标定视角参考帧是 "
                                    f"{cv.frame_size[0]}x{cv.frame_size[1]}；"
                                    f"检测区域按参考帧坐标绘制，尺寸不同会偏位",
                            station.id))
                # 运行时每个启用相机都会建 pipeline，RoiConfig 必须有 valid main_board；
                # 整个标定全空时由 validate_recipe 给一条“空标定”，这里不再重复
                if not calib_empty:
                    main = cv.group("main_board")
                    if main is None:
                        issues.append(Issue(
                            "error", f"相机 {cid} 的标定里没有整板（工件平面）"
                                     f"检测区域组；检测无法初始化", station.id))
                    elif not main.rois:
                        issues.append(Issue(
                            "error", f"相机 {cid} 的整板检测区域组是空的"
                                     f"（0 个检测区域）；检测无法初始化", station.id))
                    else:
                        problem = _quad_problem(main.rois[0].quad)
                        if problem:
                            issues.append(Issue(
                                "error", f"相机 {cid} 的整板检测区域坐标无效：{problem}",
                                station.id))
                        if getattr(main, "copied_from", ""):
                            issues.append(Issue(
                                "warn", f"相机 {cid} 的整板检测区域继承自 "
                                        f"{main.copied_from}，还没有按这台相机重画；"
                                        f"确认后请在工位页点「检测区域已重画」",
                                station.id))
        if cam.mono and recipe is not None:
            color_steps = []
            for s in recipe.steps:
                if not s.enabled or s.detector != "edge_sticker":
                    continue
                sv = [str(v) for v in (s.views or []) if str(v).strip()] or [str(primary.id)]
                if cid in sv:
                    color_steps.append(s)
            if color_steps:
                names = "、".join((s.name or s.id) for s in color_steps[:3])
                issues.append(Issue(
                    "warn", f"相机 {cid} 是黑白模式：配方里的 {names} 依赖黄色等颜色判据，"
                            "运行时将走实验性灰度判据，建议用彩色或先做 A/B 复核",
                    station.id))

    # ---- 配方视角引用必须存在且启用 ----
    if recipe is not None:
        assigned: dict[str, set] = {}
        primary_id = str(primary.id)
        for p in compile_plan(recipe):
            for vid in step_view_ids(p, calib, primary_id):
                assigned.setdefault(vid, set()).add(p.id)
        for cam in cams:
            if (bool(cam.enabled) and bool(cam.required)
                    and not assigned.get(str(cam.id))):
                issues.append(Issue(
                    "warn", f"相机 {cam.id} 是必须的相机但没有分配任何工步；"
                            f"仍会录像，但不阻塞开件/不会触发 view_lost",
                    station.id))
        for st in recipe.steps:
            if not st.enabled:
                continue
            for vid in (st.views or []):
                cam = station.camera_by_id(str(vid))
                if cam is None:
                    issues.append(Issue(
                        "error", f"工步引用的相机 {vid} 不在工位里", st.name or st.id))
                elif not bool(cam.enabled):
                    issues.append(Issue(
                        "error", f"工步引用的相机 {vid} 已停用", st.name or st.id))
            if st.detector == "marker_tip":
                for vid in step_view_ids(st, calib, primary_id):
                    cam = station.camera_by_id(str(vid))
                    if cam is None:
                        continue
                    m = dict(getattr(cam, "marker", {}) or {})
                    enabled = bool(m.get("enable", m.get("enabled", False)))
                    if (not enabled
                            or str(m.get("role") or "shadow").lower() == "off"):
                        issues.append(Issue(
                            "warn",
                            f"「{st.action_name()}」需要图码定位，但相机 {vid} 的"
                            f"标记定位未启用；请到 工位→相机 点「标记定位…」配置",
                            st.action_name() or st.id))
    return issues


# --------------------------------------------------------------------- 序列化
def _dc(cls, data: dict | None):
    """按 dataclass 字段过滤后构造，忽略未知键（配置向前兼容）。"""
    if not isinstance(data, dict):
        return cls()
    names = {f.name for f in cls.__dataclass_fields__.values()}
    return cls(**{k: v for k, v in data.items() if k in names})


def station_from_dict(data: dict) -> Station:
    data = data or {}
    st = _dc(Station, data)
    st.camera = _dc(CameraConfig, data.get("camera"))
    st.tracking = _dc(TrackingConfig, data.get("tracking"))
    st.policy = _dc(PolicyConfig, data.get("policy"))
    cams: list = []
    for i, cd in enumerate(data.get("cameras") or []):
        if not isinstance(cd, dict):
            continue
        cam = _dc(CameraConfig, cd)
        if not str(cam.id or "").strip():
            cam.id = f"CAM{i + 1}"
        if not str(cam.name or "").strip():
            cam.name = f"视角 {cam.id}"
        cams.append(cam)
    if not cams:
        cam = st.camera
        if not str(cam.id or "").strip():
            cam.id = "CAM1"
        if not str(cam.name or "").strip():
            cam.name = "主视角"
        cams = [cam]
    elif len(cams) == 1 and isinstance(data.get("camera"), dict):
        # 单相机兼容：旧工位页只编辑 camera，不维护 cameras。单路时以 camera
        # 为准，避免旧界面保存后 cameras 里留下过期的一份。新字段（id/role/
        # backend/fourcc/buffer_size）若旧界面没写，则从 cameras 里保留。
        cam = st.camera
        raw_cam = data.get("camera") or {}
        src = cams[0]
        for fname in ("id", "name", "enabled", "required", "role", "backend",
                      "fourcc", "buffer_size", "hik_serial", "exposure_us",
                      "gain_db", "trigger_mode", "color_r_gain",
                      "color_g_gain", "color_b_gain", "intrinsics",
                      "hfov_deg", "marker"):
            if fname not in raw_cam:
                setattr(cam, fname, getattr(src, fname))
        if not str(cam.id or "").strip():
            cam.id = str(src.id or "CAM1")
        if not str(cam.name or "").strip():
            cam.name = str(src.name or "主视角")
        cams = [cam]
    st.cameras = cams
    # 旧字段 camera 始终镜像主相机；旧代码/工具只读它也能工作
    st.camera = st.sync_primary_camera()
    st.schema = SCHEMA_VERSION
    return st


def _gate_from_dict(data: dict | None) -> GateRule:
    """读 v2 的 gate；没有时回退 v1 的 unlock。"""
    if not isinstance(data, dict):
        return GateRule()
    rule = _dc(GateRule, data)
    rule.mode = normalize_gate_mode(rule.mode)
    rule.on_fallback = str(rule.on_fallback or "unlock")
    return rule


def recipe_from_dict(data: dict) -> Recipe:
    source_schema = int((data or {}).get("schema", 1) or 1)
    rc = _dc(Recipe, data)
    rc.runtime = _dc(RuntimeConfig, (data or {}).get("runtime"))
    steps = []
    for i, sd in enumerate((data or {}).get("steps", []) or []):
        sd = sd or {}
        st = _dc(StepDef, sd)
        # v1 的字段名是 unlock/prev；v2 是 gate/after
        st.gate = _gate_from_dict(sd.get("gate") or sd.get("unlock"))
        legacy_unlock = sd.get("unlock") or {}
        legacy_mode = str(legacy_unlock.get("mode") or "")
        if source_schema < 2 and legacy_mode == "any_prev_done":
            # v1 的“任一前序完成”在 v2 里统一收成线性链：
            # 顺序由数组决定，前一步完成才解锁下一步；要并行请显式选 after_any_prev。
            st.gate.mode = "after_step"
            st.gate.after = steps[i - 1].id if i > 0 else ""
        if source_schema < 2:
            # v1 的 fallback_s 是旧流水线专用的“焊环兜底”，不能直接当成
            # 新模型的通用兜底，否则每步等 14 秒都会绕过前序。迁移后默认关闭，
            # 需要放行请显式启用 tolerance。
            st.gate.fallback_s = 0.0
        if st.gate.mode == "after_progress" and not st.gate.after:
            st.gate.after = str(legacy_unlock.get("prev") or "")
        st.complete = _dc(CompleteRule, sd.get("complete"))
        st.tolerance = _dc(ToleranceRule, sd.get("tolerance"))
        st.detector = sd.get("detector", st.detector)
        # 缺省参数用规格默认值补齐，保证“配置只写想改的项”也能跑
        st.params = {**default_params(st.detector), **(sd.get("params") or {})}
        st.name = str(sd.get("name") or st.name or "工步")
        st.action = str(sd.get("action") or st.action or strip_step_prefix(st.name))
        if source_schema < 2:
            # v1 的 name 里带“步骤N”，迁移后只保留纯动作名，序号由数组下标渲染
            st.name = st.action
        elif _STEP_PREFIX.match(st.name or ""):
            st.name = st.action
        st.phase = str(sd.get("phase") or _DEFAULT_PHASE.get(st.detector, ""))
        # 多视角：允许 JSON 里写成数组或逗号分隔字符串
        raw_views = sd.get("views", getattr(st, "views", None))
        if isinstance(raw_views, str):
            raw_views = [v.strip() for v in raw_views.split(",")]
        st.views = [str(v).strip() for v in (raw_views or []) if str(v).strip()]
        st.fusion = str(sd.get("fusion", getattr(st, "fusion", "primary")) or "primary")
        try:
            st.quorum = max(1, int(sd.get("quorum", getattr(st, "quorum", 1)) or 1))
        except (TypeError, ValueError):
            st.quorum = 1
        if not st.id:
            st.id = f"s{i + 1}"
        # 线性默认：after 没写时指向前一步
        if st.gate.mode in ("after_step", "after_progress") and not st.gate.after and i > 0:
            st.gate.after = steps[i - 1].id
        steps.append(st)
    rc.steps = steps
    rc.schema = SCHEMA_VERSION
    rc.revision = max(1, int(getattr(rc, "revision", 1) or 1))
    rc.status = str(getattr(rc, "status", "") or "active")
    rc.tags = list(getattr(rc, "tags", []) or [])
    rc.description = str(getattr(rc, "description", "") or "")
    rc.updated_at = str(getattr(rc, "updated_at", "") or "")
    return rc


def _roi_group_from_dict(gd: dict | None) -> RoiGroup:
    gd = gd or {}
    g = _dc(RoiGroup, gd)
    g.rois = [_dc(RoiQuad, rd) for rd in (gd.get("rois") or []) if isinstance(rd, dict)]
    g.copied_from = str(g.copied_from or "")
    return g


def _calib_view_from_dict(vd: dict | None) -> CalibrationView:
    vd = vd or {}
    v = _dc(CalibrationView, vd)
    v.camera_id = str(v.camera_id or "CAM1").strip() or "CAM1"
    v.name = str(v.name or "")
    v.source_video = str(v.source_video or "")
    v.reference_image = str(v.reference_image or "")
    v.reference_time = float(v.reference_time or 0.0)
    fs = tuple(v.frame_size or (1920, 1080))
    rs = tuple(v.rectified_size or (1300, 430))
    v.frame_size = (int(fs[0]), int(fs[1]))
    v.rectified_size = (int(rs[0]), int(rs[1]))
    v.groups = [_roi_group_from_dict(gd) for gd in (vd.get("groups") or [])
                if isinstance(gd, dict)]
    v.note = str(v.note or "")
    return v


def calibration_from_dict(data: dict) -> Calibration:
    """加载标定；兼容旧的“顶层 groups”单视角格式和新的 views 多视角格式。"""
    data = data or {}
    raw_views = data.get("views")
    views: list = []
    if isinstance(raw_views, list) and raw_views:
        for i, vd in enumerate(raw_views):
            if not isinstance(vd, dict):
                continue
            v = _calib_view_from_dict(vd)
            if not str(v.camera_id or "").strip():
                v.camera_id = f"CAM{i + 1}"
            views.append(v)
    if not views:
        # 旧格式：顶层 source_video/reference_time/frame_size/groups
        groups = [_roi_group_from_dict(gd) for gd in (data.get("groups") or [])
                  if isinstance(gd, dict)]
        fs = tuple(data.get("frame_size") or (1920, 1080))
        rs = tuple(data.get("rectified_size") or (1300, 430))
        views = [CalibrationView(
            camera_id="CAM1", name="主视角",
            source_video=str(data.get("source_video", "") or ""),
            reference_time=float(data.get("reference_time", 0.0) or 0.0),
            reference_image=str(data.get("reference_image", "") or ""),
            frame_size=(int(fs[0]), int(fs[1])),
            rectified_size=(int(rs[0]), int(rs[1])),
            groups=groups, note=str(data.get("note", "") or ""),
        )]
    return Calibration(id=str(data.get("id") or "CL01"),
                       name=str(data.get("name") or "默认标定"),
                       views=views)


def calibration_to_dict(cal: Calibration) -> dict:
    """显式序列化：一个文件 + views 子结构，不再依赖 asdict(calib)。"""
    views = []
    for v in cal.views or []:
        views.append({
            "camera_id": str(v.camera_id),
            "name": str(v.name or ""),
            "source_video": str(v.source_video or ""),
            "reference_time": float(v.reference_time or 0.0),
            "reference_image": str(v.reference_image or ""),
            "frame_size": [int(v.frame_size[0]), int(v.frame_size[1])],
            "rectified_size": [int(v.rectified_size[0]), int(v.rectified_size[1])],
            "groups": [asdict(g) for g in (v.groups or [])],
            "note": str(v.note or ""),
        })
    return {"schema": SCHEMA_VERSION, "id": str(cal.id),
            "name": str(cal.name or ""), "views": views}


def to_dict(obj) -> dict:
    if isinstance(obj, Calibration):
        return calibration_to_dict(obj)
    return asdict(obj)


def write_json(path: str | Path, data: dict) -> None:
    """原子写盘：先写临时文件再替换，避免写到一半被主程序热重载读到坏 JSON。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def read_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)

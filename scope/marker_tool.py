"""ArUco / AprilTag 工具定位：标记检测 → 单目位姿 → 工具尖端。

移植自 ``E:\\c#code\\ArUcoAprilTag``（C# / OpenCvSharp），坐标与 JSON 格式保持一致，
C# 调试台与 SCOPE 可以共用同一份 ``camera.json`` 与 ``toolboard.json``。

约定（与 C# 版一致，不要改）：

- ``solvePnP`` 输出满足 ``X_camera = R * X_marker + t``；
- 标记对象点顺序 **TL、TR、BR、BL**（从标记正面看，+Y 向上），
  正面平行时 ``R ≈ diag(1, -1, -1)``；
- ``single``：尖端 = 标记局部 ``(0, 0, -tip_offset_mm)``，正值沿标记 -Z
  （屏幕背面 / 工具内部，朝尖端）；
- ``board``：Board 原点 = 帽底边/工具底部参考中心，+Z 沿机身向上，
  +X 指向 0 号标记；尖端 = 原点沿 -Z 偏移 ``tip_offset_mm``
  （0 表示原点就是尖端；电批六棱台帽填帽底边到批头尖的向下距离）。

本模块只做“图像 → 尖端/位姿”，不依赖 SCOPE 的 ROI/检测器；调用方负责
把尖端从原始帧坐标映射到矫正图坐标。
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------- 标记家族
# 全部走 OpenCV 的 ArUco 模块解码（AprilTag 也是 DICT_APRILTAG_*，不是官方 C 库）。
FAMILIES = {
    "aruco4x4_50": {
        "display": "ArUco 4x4_50", "dictionary": "DICT_4X4_50",
        "data_bits": 4, "modules": 6, "max_id": 49, "correction_bits": 1,
    },
    "apriltag36h11": {
        "display": "AprilTag 36h11", "dictionary": "tag36h11",
        "data_bits": 6, "modules": 8, "max_id": 586, "correction_bits": 5,
    },
    "apriltag25h9": {
        "display": "AprilTag 25h9", "dictionary": "tag25h9",
        "data_bits": 5, "modules": 7, "max_id": 34, "correction_bits": 4,
    },
    "apriltag16h5": {
        "display": "AprilTag 16h5", "dictionary": "tag16h5",
        "data_bits": 4, "modules": 6, "max_id": 29, "correction_bits": 2,
    },
}
DEFAULT_FAMILY = "aruco4x4_50"

# 六棱台帽标准版（与 tools/gen_crown_stl.py 的默认输出及
# out/crown_stl/*_stickers.txt 一一对应）。配置台“六棱台帽”下拉框、
# tools/gen_tool_board.py --crown-preset、tools/marker_replay.py --crown
# 共用这一份参数，保证三种规格都能作为独立选项生成/识别。
# 帽子的几何与标记家族相互独立：同一顶帽子可以用 ArUco 4x4_50 或
# AprilTag 36h11 等任一已打印的家族，对应各自的 Board 文件。
def _crown_board_path(deg: str, family: str) -> str:
    if family == DEFAULT_FAMILY:
        return f"config/tools/driver_crown_board_{deg}deg.json"
    return f"config/tools/driver_crown_board_{deg}deg_{family}.json"


CROWN_PRESETS = {
    "45": {
        "label": "45°（侧码 12mm / 顶码 23mm）",
        "family": DEFAULT_FAMILY,
        "bottom_across_flats_mm": 65.5,
        "top_across_flats_mm": 40.0,
        "facet_angle_deg": 45.0,
        "bevel_edge_mm": 12.0,
        "top_edge_mm": 23.0,
        "bevel_start_id": 1,
        "top_id": 0,
        "board_files": {fam: _crown_board_path("45", fam)
                        for fam in FAMILIES},
        "stl_file": "out/crown_stl/crown_65.5x40_45deg.stl",
    },
    "52": {
        "label": "52°（侧码 14.5mm / 顶码 23mm）",
        "family": DEFAULT_FAMILY,
        "bottom_across_flats_mm": 65.5,
        "top_across_flats_mm": 40.0,
        "facet_angle_deg": 52.0,
        "bevel_edge_mm": 14.5,
        "top_edge_mm": 23.0,
        "bevel_start_id": 1,
        "top_id": 0,
        "board_files": {fam: _crown_board_path("52", fam)
                        for fam in FAMILIES},
        "stl_file": "out/crown_stl/crown_65.5x40_52deg.stl",
    },
    "60": {
        "label": "60°（侧码 19mm / 顶码 23mm）",
        "family": DEFAULT_FAMILY,
        "bottom_across_flats_mm": 65.5,
        "top_across_flats_mm": 40.0,
        "facet_angle_deg": 60.0,
        "bevel_edge_mm": 19.0,
        "top_edge_mm": 23.0,
        "bevel_start_id": 1,
        "top_id": 0,
        "board_files": {fam: _crown_board_path("60", fam)
                        for fam in FAMILIES},
        "stl_file": "out/crown_stl/crown_65.5x40_60deg.stl",
    },
}
for _preset in CROWN_PRESETS.values():
    # 兼容旧调用：board_file 默认指向 ArUco 4x4_50 版本
    _preset["board_file"] = _preset["board_files"][DEFAULT_FAMILY]
CROWN_PRESET_ORDER = ("45", "52", "60")


def crown_board_file(key: str, family: str | None = "aruco4x4_50") -> str:
    """返回某一帽版本在指定标记家族下的 Board 文件路径；没有则返回空串。"""
    preset = CROWN_PRESETS.get(str(key)) or CROWN_PRESETS["45"]
    fam = family_key(family or DEFAULT_FAMILY)
    files = preset.get("board_files") or {}
    if fam in files:
        return str(files[fam])
    return str(preset.get("board_file") or "") if fam == DEFAULT_FAMILY else ""

_DICT_CONST = {
    "DICT_4X4_50": "DICT_4X4_50",
    "tag36h11": "DICT_APRILTAG_36h11",
    "tag25h9": "DICT_APRILTAG_25h9",
    "tag16h5": "DICT_APRILTAG_16h5",
}


def family_info(key_or_name: str | None) -> dict:
    """按 key / 字典名 / 显示名查家族；未知值退回默认家族。"""
    value = str(key_or_name or "").strip()
    if not value:
        return FAMILIES[DEFAULT_FAMILY]
    for key, info in FAMILIES.items():
        if value.lower() in (key.lower(), info["dictionary"].lower(),
                             info["display"].lower()):
            return info
    return FAMILIES[DEFAULT_FAMILY]


def family_key(key_or_name: str | None) -> str:
    value = str(key_or_name or "").strip().lower()
    for key, info in FAMILIES.items():
        if value in (key.lower(), info["dictionary"].lower(),
                     info["display"].lower()):
            return key
    return DEFAULT_FAMILY


def _dictionary(family: dict):
    name = _DICT_CONST[family["dictionary"]]
    const = getattr(cv2.aruco, name, None)
    if const is None:
        raise RuntimeError(f"当前 OpenCV 不支持字典 {name}")
    return cv2.aruco.getPredefinedDictionary(const)


def generate_marker(key_or_name: str, marker_id: int,
                    side_px: int, border_bits: int = 1) -> np.ndarray:
    """生成标记灰度图（黑边外沿 = side_px）。OpenCV 4.6/4.7+ 两种 API 都兼容。"""
    fam = family_info(key_or_name)
    if marker_id < 0 or marker_id > int(fam["max_id"]):
        raise ValueError(f"{fam['display']} 的 ID 范围是 0~{fam['max_id']}")
    side_px = int(side_px)
    if side_px < 20:
        raise ValueError("标记像素边长太小")
    dictionary = _dictionary(fam)
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dictionary, int(marker_id),
                                             side_px, None, int(border_bits))
    return cv2.aruco.drawMarker(dictionary, int(marker_id), side_px, None,
                                int(border_bits))


def marker_with_quiet_zone(key_or_name: str, marker_id: int,
                           marker_px: int = 1500,
                           quiet_px: int = 250) -> np.ndarray:
    """手机屏显示用：标记 + 四周白色静区。"""
    marker = generate_marker(key_or_name, marker_id, marker_px)
    total = int(marker_px) + int(quiet_px) * 2
    canvas = np.full((total, total), 255, np.uint8)
    canvas[quiet_px:quiet_px + marker_px, quiet_px:quiet_px + marker_px] = marker
    return canvas


# --------------------------------------------------------------------- 相机内参
@dataclass
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: np.ndarray
    calibrated: bool = False
    source: str = ""
    warning: str = ""

    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], np.float64)

    def dist(self) -> np.ndarray:
        return np.asarray(self.distortion, np.float64).reshape(-1, 1)

    def scaled(self, factor: float) -> "Intrinsics":
        s = float(factor)
        return Intrinsics(width=int(round(self.width * s)),
                          height=int(round(self.height * s)),
                          fx=self.fx * s, fy=self.fy * s,
                          cx=self.cx * s, cy=self.cy * s,
                          distortion=self.distortion.copy(),
                          calibrated=self.calibrated,
                          source=self.source, warning=self.warning)

    def info(self) -> str:
        kind = "标定" if self.calibrated else "近似"
        return (f"{kind}内参 {self.width}x{self.height} "
                f"fx={self.fx:.1f} fy={self.fy:.1f} "
                f"cx={self.cx:.1f} cy={self.cy:.1f}")

    @classmethod
    def approximate(cls, width: int, height: int,
                    hfov_deg: float = 60.0) -> "Intrinsics":
        width = max(1, int(width))
        height = max(1, int(height))
        fov = float(np.clip(float(hfov_deg or 60.0), 10.0, 170.0))
        fx = 0.5 * width / math.tan(math.radians(fov) * 0.5)
        return cls(width=width, height=height, fx=fx, fy=fx,
                   cx=width / 2.0, cy=height / 2.0,
                   distortion=np.zeros(5, np.float64), calibrated=False,
                   source=f"近似内参 (HFOV {fov:g}°)",
                   warning="未加载相机标定，t 为近似值；尖端 2D 误差约 2~4px，"
                           "精密 mm 测量请先做棋盘格标定")

    @classmethod
    def load(cls, path: str | Path, width: int, height: int,
             hfov_deg: float = 60.0) -> "Intrinsics":
        """读 camera.json（与 C# 版同格式）；失败时回退近似内参。"""
        text = str(path or "").strip()
        if not text:
            intr = cls.approximate(width, height, hfov_deg)
            intr.warning = "未配置相机内参文件，使用近似内参（尖端约 2~4px 误差）"
            return intr
        p = Path(text)
        if not p.is_absolute():
            p = (workspace_root() / p).resolve()
        if not p.is_file():
            intr = cls.approximate(width, height, hfov_deg)
            intr.warning = f"未找到内参文件 {p.name}，使用近似内参"
            return intr
        try:
            with open(p, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            fx = float(data.get("fx", 0.0) or 0.0)
            fy = float(data.get("fy", 0.0) or 0.0)
            if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0 and fy > 0):
                intr = cls.approximate(width, height, hfov_deg)
                intr.warning = f"内参文件 {p.name} 的 fx/fy 无效，已回退近似内参"
                return intr
            iw = int(data.get("imageWidth", 0) or 0)
            ih = int(data.get("imageHeight", 0) or 0)
            cx = float(data.get("cx", 0.0) or 0.0)
            cy = float(data.get("cy", 0.0) or 0.0)
            if cx <= 0:
                cx = width / 2.0
            if cy <= 0:
                cy = height / 2.0
            warnings = []
            if iw > 0 and ih > 0 and (iw != width or ih != height):
                sx = width / float(iw)
                sy = height / float(ih)
                fx *= sx
                fy *= sy
                cx *= sx
                cy *= sy
                warnings.append(f"内参已从 {iw}x{ih} 缩放到 {width}x{height}")
            if abs(fx - fy) > 0.02 * max(fx, fy):
                warnings.append("fx/fy 差异较大，请确认标定文件对应本相机")
            dist = _normalize_distortion(data.get("distortion"))
            return cls(width=int(width), height=int(height), fx=fx, fy=fy,
                       cx=cx, cy=cy, distortion=dist, calibrated=True,
                       source=f"标定文件 {p.name}",
                       warning="; ".join(warnings))
        except Exception as exc:                      # noqa: BLE001
            intr = cls.approximate(width, height, hfov_deg)
            intr.warning = f"读取内参文件 {p.name} 失败（{exc}），已回退近似内参"
            return intr


def _normalize_distortion(source) -> np.ndarray:
    if not source:
        return np.zeros(5, np.float64)
    try:
        vals = [float(v) if math.isfinite(float(v)) else 0.0 for v in source]
    except (TypeError, ValueError):
        return np.zeros(5, np.float64)
    if len(vals) in (4, 5, 8, 12, 14):
        return np.asarray(vals, np.float64)
    if len(vals) < 4:
        return np.asarray(vals + [0.0] * (5 - len(vals)), np.float64)
    return np.asarray(vals[:5], np.float64)


# --------------------------------------------------------------------- 数据模型
@dataclass
class DetectedMarker:
    id: int
    corners: np.ndarray                   # 4x2，TL,TR,BR,BL
    edge_avg_px: float
    edge_min_px: float
    edge_max_px: float
    center: tuple = (0.0, 0.0)
    is_tracked: bool = False              # True=光流跟踪，本帧未重新解码


@dataclass
class ToolBoardMarker:
    id: int
    edge_mm: float
    azimuth_deg: float
    in_plane_deg: float
    center_mm: tuple
    corners_mm: np.ndarray                # 4x3，TL,TR,BR,BL（工具坐标系）

    def to_dict(self) -> dict:
        return {
            "id": int(self.id),
            "edgeLengthMm": round(float(self.edge_mm), 4),
            "azimuthDeg": round(float(self.azimuth_deg), 3),
            "inPlaneRotationDeg": round(float(self.in_plane_deg), 3),
            "centerToolMm": [round(float(v), 4) for v in self.center_mm],
            "cornersToolMm": [[round(float(v), 4) for v in c]
                              for c in np.asarray(self.corners_mm)],
        }


@dataclass
class ToolBoard:
    name: str = "ToolBoard"
    dictionary: str = "DICT_4X4_50"
    radius_mm: float = 0.0
    markers: list = field(default_factory=list)
    source_path: str = ""
    warnings: list = field(default_factory=list)   # 几何校验警告（加载时填充）

    def find(self, marker_id: int) -> ToolBoardMarker | None:
        for m in self.markers:
            if int(m.id) == int(marker_id):
                return m
        return None

    @property
    def ids(self) -> list:
        return [int(m.id) for m in self.markers]

    @classmethod
    def load(cls, path: str | Path,
             expected_dictionary: str | None = None) -> "ToolBoard":
        p = Path(str(path or ""))
        if not p.is_absolute():
            p = (workspace_root() / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Board 文件不存在：{p}")
        with open(p, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        dict_name = str(data.get("dictionary") or expected_dictionary
                        or "DICT_4X4_50").strip()
        if dict_name not in _DICT_CONST:
            raise ValueError(f"不支持的 Board 字典：{dict_name}")
        if (expected_dictionary
                and dict_name.lower() != str(expected_dictionary).lower()):
            raise ValueError(
                f"Board 字典是 {dict_name}，当前标记家族是 {expected_dictionary}；"
                "请按当前家族重新打印/标定 Board")
        origin = str(data.get("origin") or "bottomCenter")
        axis = str(data.get("axis") or "+Z-up")
        if origin.lower() != "bottomcenter":
            raise ValueError(f"Board 原点约定必须是 bottomCenter，当前为 {origin}")
        if axis.lower() != "+z-up":
            raise ValueError(f"Board 轴向约定必须是 +Z-up，当前为 {axis}")
        raw_markers = data.get("markers") or []
        if not raw_markers:
            raise ValueError("Board 至少需要 1 个标记")
        if len(raw_markers) > 16:
            raise ValueError("Board 标记数量过多（最多 16 个）")
        radius = float(data.get("cylinderRadiusMm", 0.0) or 0.0)
        markers = []
        seen = set()
        for raw in raw_markers:
            if not isinstance(raw, dict):
                continue
            mid = int(raw.get("id", -1))
            if mid in seen:
                raise ValueError(f"Board 中存在重复 ID：{mid}")
            seen.add(mid)
            edge = float(raw.get("edgeLengthMm", 0.0) or 0.0)
            if not math.isfinite(edge) or edge <= 0:
                raise ValueError(f"标记 {mid} 的边长无效")
            corners = _parse_corners(raw, mid)
            center = _marker_center(raw, corners)
            r_eff = math.hypot(float(center[0]), float(center[1]))
            if radius <= 0 and r_eff > 0:
                radius = r_eff
            az = raw.get("azimuthDeg")
            if az is None:
                az = math.degrees(math.atan2(float(center[1]),
                                             float(center[0])))
            markers.append(ToolBoardMarker(
                id=mid, edge_mm=edge, azimuth_deg=float(az),
                in_plane_deg=float(raw.get("inPlaneRotationDeg", 0.0) or 0.0),
                center_mm=tuple(float(v) for v in center),
                corners_mm=np.asarray(corners, np.float32).reshape(4, 3)))
        if not markers:
            raise ValueError("Board 中没有有效标记")
        markers.sort(key=lambda m: int(m.id))
        board = cls(name=str(data.get("name") or p.stem),
                    dictionary=dict_name, radius_mm=float(radius),
                    markers=markers, source_path=str(p))
        issues = validate_board(board)
        errors = [msg for sev, _mid, msg in issues if sev == "error"]
        if errors:
            raise ValueError("Board 几何校验失败：" + " ".join(errors))
        board.warnings = [msg for sev, _mid, msg in issues if sev == "warning"]
        return board

    def save(self, path: str | Path) -> str:
        p = Path(str(path or ""))
        if not p.is_absolute():
            p = (workspace_root() / p).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "name": self.name,
            "dictionary": self.dictionary,
            "origin": "bottomCenter",
            "axis": "+Z-up",
            "cylinderRadiusMm": round(float(self.radius_mm), 4),
            "markers": [m.to_dict() for m in self.markers],
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return str(p)


def _parse_corners(raw: dict, marker_id: int) -> list:
    corners = raw.get("cornersToolMm")
    if isinstance(corners, list) and len(corners) == 4:
        out = []
        for c in corners:
            if not (isinstance(c, (list, tuple)) and len(c) == 3):
                raise ValueError(f"标记 {marker_id} 的角点无效")
            out.append([float(v) for v in c])
        return out
    center = raw.get("centerToolMm")
    if isinstance(center, (list, tuple)) and len(center) == 3:
        cx, cy, cz = (float(v) for v in center)
        radius = math.hypot(cx, cy)
        if radius <= 0:
            raise ValueError(f"标记 {marker_id} 的中心无法推导出有效半径")
        az = math.degrees(math.atan2(cy, cx))
        return generate_board_marker(
            marker_id, float(raw.get("edgeLengthMm", 0.0) or 0.0),
            radius, cz, az,
            float(raw.get("inPlaneRotationDeg", 0.0) or 0.0))["corners"]
    raise ValueError(f"标记 {marker_id} 缺少 cornersToolMm，也无法从 centerToolMm 推导")


def _marker_center(raw: dict, corners: list) -> tuple:
    center = raw.get("centerToolMm")
    if isinstance(center, (list, tuple)) and len(center) == 3:
        return tuple(float(v) for v in center)
    arr = np.asarray(corners, np.float64)
    return tuple(float(v) for v in arr.mean(axis=0))


def generate_board_marker(marker_id: int, edge_mm: float, radius_mm: float,
                          axial_mm: float, azimuth_deg: float,
                          in_plane_deg: float = 0.0,
                          normal_tilt_deg: float = 0.0) -> dict:
    """生成工具坐标系下的 3D 角点（与 C# 版通用公式一致）。

    - ``radius_mm``：标记中心到工具轴线的半径；0 = 轴线上（例如顶面中心）；
    - ``normal_tilt_deg``：标记法线相对水平面的倾角。0=圆柱侧面（法线径向），
      45=斜面，90=顶面（法线沿 +Z）。
    """
    if marker_id < 0:
        raise ValueError("标记 ID 不能为负数")
    if not (math.isfinite(edge_mm) and edge_mm > 0):
        raise ValueError("标记边长必须大于 0")
    if not (math.isfinite(radius_mm) and radius_mm >= 0):
        raise ValueError("标记中心半径不能为负")
    if not (math.isfinite(normal_tilt_deg) and -90 <= normal_tilt_deg <= 90):
        raise ValueError("法线倾角必须在 -90~90° 之间")
    th = math.radians(azimuth_deg)
    ph = math.radians(in_plane_deg)
    beta = math.radians(normal_tilt_deg)
    tx, ty = -math.sin(th), math.cos(th)
    # 面内“向上”方向：β=0 时是工具 +Z；β=90 时指向轴线（-径向）
    ux = -math.sin(beta) * math.cos(th)
    uy = -math.sin(beta) * math.sin(th)
    uz = math.cos(beta)
    x_axis = np.array([math.cos(ph) * tx + math.sin(ph) * ux,
                       math.cos(ph) * ty + math.sin(ph) * uy,
                       math.sin(ph) * uz])
    y_axis = np.array([-math.sin(ph) * tx + math.cos(ph) * ux,
                       -math.sin(ph) * ty + math.cos(ph) * uy,
                       math.cos(ph) * uz])
    center = np.array([math.cos(th) * radius_mm, math.sin(th) * radius_mm,
                       axial_mm], np.float64)
    half = edge_mm / 2.0
    local = [(-half, half), (half, half), (half, -half), (-half, -half)]
    corners = [center + x_axis * x + y_axis * y for x, y in local]
    return {
        "id": int(marker_id), "edgeLengthMm": float(edge_mm),
        "azimuthDeg": float(azimuth_deg),
        "inPlaneRotationDeg": float(in_plane_deg),
        "centerToolMm": [float(v) for v in center],
        "corners": [[float(v) for v in c] for c in corners],
    }


def build_board(marker_count: int = 6, radius_mm: float = 20.0,
                axial_mm: float = 100.0, edge_mm: float = 12.0,
                family: str = DEFAULT_FAMILY,
                in_plane_deg: float = 0.0,
                normal_tilt_deg: float = 0.0) -> ToolBoard:
    """按等角环绕生成 Board（占位值，正式使用必须按实测重填）。"""
    fam = family_info(family)
    count = max(1, min(int(marker_count), int(fam["max_id"]) + 1, 12))
    markers = []
    for i in range(count):
        data = generate_board_marker(
            i, edge_mm, radius_mm, axial_mm, i * 360.0 / count,
            in_plane_deg, normal_tilt_deg)
        markers.append(ToolBoardMarker(
            id=i, edge_mm=edge_mm, azimuth_deg=data["azimuthDeg"],
            in_plane_deg=in_plane_deg, center_mm=tuple(data["centerToolMm"]),
            corners_mm=np.asarray(data["corners"], np.float32)))
    return ToolBoard(name="工具环绕标记 Board", dictionary=fam["dictionary"],
                     radius_mm=float(radius_mm), markers=markers)


# ------------------------------------------------------------------ Board 校验
def marker_normal(corners_mm) -> np.ndarray:
    """由 4 个角点（TL,TR,BR,BL）算单位法线：n = (TR-TL) × (TL-BL)。"""
    c = np.asarray(corners_mm, np.float64).reshape(4, 3)
    x = c[1] - c[0]
    y = c[0] - c[3]
    n = np.cross(x, y)
    length = float(np.linalg.norm(n))
    if length < 1e-9:
        return np.zeros(3, np.float64)
    return n / length


def is_top_facing_corners(corners_mm, threshold: float = 0.85) -> bool:
    """法线接近工具 +Z（顶面/近顶面）的标记。"""
    n = marker_normal(corners_mm)
    return bool(abs(float(n[2])) > threshold)


def validate_board(board: ToolBoard) -> list:
    """检查 Board 配置的几何合理性（不需要相机）。

    返回 ``[(severity, marker_id, message), ...]``，severity 为 "error"/"warning"。
    """
    issues = []
    if not board.markers:
        issues.append(("error", None, "Board 没有任何标记。"))
        return issues
    if not (math.isfinite(board.radius_mm) and board.radius_mm > 0):
        issues.append(("warning", None, "圆柱半径 R 未设置或无效。"))

    for marker in board.markers:
        corners = np.asarray(marker.corners_mm, np.float64)
        if corners.shape != (4, 3):
            issues.append(("error", marker.id,
                           f"ID {marker.id} 的角点数量不是 4。"))
            continue
        sides = [float(np.linalg.norm(corners[(i + 1) % 4] - corners[i]))
                 for i in range(4)]
        mn, mx = min(sides), max(sides)
        if mn <= 0:
            issues.append(("error", marker.id, f"ID {marker.id} 的角点边长无效。"))
            continue
        ratio = mx / mn
        if ratio > 1.10:
            issues.append(("error", marker.id,
                           f"ID {marker.id} 的 4 条边长差异过大"
                           f"（{mn:.2f}~{mx:.2f} mm），角点顺序可能错误。"))
        elif ratio > 1.03:
            issues.append(("warning", marker.id,
                           f"ID {marker.id} 的边长不完全一致"
                           f"（{mn:.2f}~{mx:.2f} mm）。"))
        d1 = float(np.linalg.norm(corners[0] - corners[2]))
        d2 = float(np.linalg.norm(corners[1] - corners[3]))
        if abs(d1 - d2) > 0.05 * max(d1, d2):
            issues.append(("warning", marker.id,
                           f"ID {marker.id} 的两条对角线长度差异较大，"
                           "可能不是正方形或角点顺序错误。"))
        avg = sum(sides) / 4.0
        if abs(avg - marker.edge_mm) > max(0.5, 0.05 * marker.edge_mm):
            issues.append(("warning", marker.id,
                           f"ID {marker.id} 声明边长 {marker.edge_mm:.1f} mm "
                           f"与角点平均边长 {avg:.1f} mm 不一致。"))
        radius = math.hypot(float(marker.center_mm[0]),
                            float(marker.center_mm[1]))
        top_facing = is_top_facing_corners(corners)
        if (not top_facing and board.radius_mm > 0
                and abs(radius - board.radius_mm)
                > max(2.0, 0.1 * board.radius_mm)):
            issues.append(("warning", marker.id,
                           f"ID {marker.id} 中心半径 {radius:.1f} mm 与 "
                           f"R={board.radius_mm:.1f} mm 不一致。"))
        if float(marker.center_mm[2]) < -0.01:
            issues.append(("warning", marker.id,
                           f"ID {marker.id} 的 z 为负"
                           f"（{float(marker.center_mm[2]):.1f} mm），"
                           "确认底部参考面。"))

    # 圆柱面重叠检查（顶面标记的方位角没有意义，跳过）
    for i in range(len(board.markers)):
        first = board.markers[i]
        for j in range(i + 1, len(board.markers)):
            second = board.markers[j]
            if (is_top_facing_corners(first.corners_mm)
                    or is_top_facing_corners(second.corners_mm)):
                continue
            diff = abs(_normalize_degrees(first.azimuth_deg
                                          - second.azimuth_deg))
            radius = board.radius_mm if board.radius_mm > 0 else 1.0
            arc = radius * math.radians(diff)
            dz = float(first.center_mm[2]) - float(second.center_mm[2])
            surface = math.hypot(arc, dz)
            required = (first.edge_mm + second.edge_mm) / 2.0 \
                + first.edge_mm / 6.0 + second.edge_mm / 6.0
            if surface < required - 0.5:
                issues.append(("warning", first.id,
                               f"ID {first.id} 和 ID {second.id} 可能重叠："
                               f"中心距离约 {surface:.1f} mm，"
                               f"含静区至少需要 {required:.1f} mm。"))
    return issues


def _normalize_degrees(angle: float) -> float:
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


@dataclass
class MarkerPose:
    rvec: np.ndarray
    tvec: np.ndarray
    rotation: np.ndarray
    reproj_rms_px: float
    tip_camera_mm: np.ndarray
    tip_px: tuple
    marker_center_px: tuple
    axis_px: tuple = (0.0, 1.0)           # 单位向量，指向工具工作端
    corners: list = field(default_factory=list)  # [(id, 4x2), ...] 当前帧角点
    geometry_valid: bool = True
    used_ids: list = field(default_factory=list)
    visible_ids: list = field(default_factory=list)
    unknown_ids: list = field(default_factory=list)
    rejected_ids: list = field(default_factory=list)
    residuals: list = field(default_factory=list)
    degraded: bool = False
    edge_px: float = 0.0
    # ---- C# v2：方向二义与多帧稳定 ----
    orientation_ambiguous: bool = False
    branch_angle_deg: float = 0.0
    is_stable: bool = False
    stability_samples: int = 0
    translation_std_mm: float = 0.0
    rotation_std_deg: float = 0.0
    used_previous_guess: bool = False
    used_corner_window: bool = False
    # ---- C# v3：尖端停留 ----
    tip_dwell_s: float = 0.0
    tip_stable: bool = False
    tip_dev_mm: float = 0.0

    def to_dict(self) -> dict:
        return _py({
            "rvec": self.rvec, "tvec": self.tvec, "R": self.rotation,
            "rms_px": self.reproj_rms_px,
            "tip_mm": self.tip_camera_mm, "tip_px": self.tip_px,
            "center_px": self.marker_center_px, "axis_px": self.axis_px,
            "used_ids": self.used_ids, "visible_ids": self.visible_ids,
            "unknown_ids": self.unknown_ids, "rejected_ids": self.rejected_ids,
            "residuals": self.residuals, "degraded": self.degraded,
            "edge_px": self.edge_px, "geometry_valid": self.geometry_valid,
            "orientation_ambiguous": self.orientation_ambiguous,
            "branch_angle_deg": self.branch_angle_deg,
            "is_stable": self.is_stable,
            "stability_samples": self.stability_samples,
            "translation_std_mm": self.translation_std_mm,
            "rotation_std_deg": self.rotation_std_deg,
            "used_previous_guess": self.used_previous_guess,
            "used_corner_window": self.used_corner_window,
            "tip_dwell_s": self.tip_dwell_s,
            "tip_stable": self.tip_stable,
            "tip_dev_mm": self.tip_dev_mm,
        })


@dataclass
class MarkerLocalization:
    ok: bool = False
    state: str = "off"                    # ok / tracking / hold / lost / fallback / off
    tip_px: tuple | None = None           # 原始帧坐标
    axis_px: tuple | None = None          # 单位向量，指向工具工作端
    conf: float = 0.0
    rms_px: float = 0.0
    edge_px: float = 0.0
    ids: list = field(default_factory=list)
    lost_frames: int = 0
    holding: bool = False
    predicted: bool = False               # 本帧为短时运动预测（无真实检出）
    degraded: bool = False                # 单码降级位姿（仅 1 个 Board 码可见）
    tracked: bool = False                 # 本帧是光流跟踪（未重新解码）
    stable: bool = False                  # 多帧稳定输出 stable=YES
    corner_window: bool = False           # 本帧输出是否来自静止多帧角点级优化
    samples: int = 0
    t_std_mm: float = 0.0
    r_std_deg: float = 0.0
    ambiguous: bool = False
    branch_deg: float = 0.0
    # ---- C# v3：尖端停留（识别中断时仍继续计时） ----
    tip_dwell_s: float = 0.0
    tip_stable: bool = False
    tip_dev_mm: float = 0.0
    reason: str = ""
    pose: MarkerPose | None = None
    info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _py({
            "ok": self.ok, "state": self.state, "tip_px": self.tip_px,
            "axis_px": self.axis_px, "conf": self.conf, "rms_px": self.rms_px,
            "edge_px": self.edge_px, "ids": self.ids,
            "lost_frames": self.lost_frames, "holding": self.holding,
            "predicted": self.predicted, "degraded": self.degraded,
            "tracked": self.tracked, "stable": self.stable,
            "corner_window": self.corner_window,
            "samples": self.samples, "t_std_mm": self.t_std_mm,
            "r_std_deg": self.r_std_deg, "ambiguous": self.ambiguous,
            "branch_deg": self.branch_deg, "reason": self.reason,
            "tip_dwell_s": self.tip_dwell_s,
            "tip_stable": self.tip_stable,
            "tip_dev_mm": self.tip_dev_mm,
            "pose": self.pose.to_dict() if self.pose is not None else None,
            "info": self.info,
        })


def _py(value):
    if isinstance(value, dict):
        return {str(k): _py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_py(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return value


# ------------------------------------------------------- 多帧稳定 / 角点中值
def _quat_from_matrix(m: np.ndarray):
    """旋转矩阵 → 单位四元数 (w,x,y,z)（Shepperd 分支）。"""
    m = np.asarray(m, np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / n, x / n, y / n, z / n)


def _matrix_from_quat(w: float, x: float, y: float, z: float) -> np.ndarray:
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], np.float64)


def _rot_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    trace = float(np.dot(a.T.ravel(), b.T.ravel()))
    return math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))


def _axis_tilt_deg(a: np.ndarray, b: np.ndarray) -> float:
    """工具轴倾角：比较 R 的第三列（工具 +Z），绕工具轴的 roll 不贡献。"""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    dot = float(np.dot(a[:, 2], b[:, 2]))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def _mean_rotation(samples: list) -> np.ndarray:
    """四元数符号对齐后平均；对 roll 差别大的样本不要直接调用。"""
    quats = np.asarray([_quat_from_matrix(s.rotation) for s in samples],
                       np.float64)
    ref = quats[0]
    signs = np.where(quats @ ref < 0.0, -1.0, 1.0)
    qsum = (quats * signs[:, None]).sum(axis=0)
    qn = float(np.linalg.norm(qsum))
    if qn < 1e-12:
        return np.asarray(samples[-1].rotation, np.float64)
    return _matrix_from_quat(*(qsum / qn))


class TipDwellTracker:
    """尖端停留计时器（C# TipDwellTracker 移植）。

    - 只看平移，不看绕工具轴的 roll（打扭力时机身转动不打断计时）；
    - 识别短暂中断时保持计时，空档超过 max_gap_s 才重置；
    - 进入半径 enter_radius_mm，退出半径 exit_radius_mm（迟滞）；
      连续 confirm_frames 帧进入半径内才算“停留”。
    """

    def __init__(self, enter_radius_mm: float = 1.5,
                 exit_radius_mm: float = 3.0,
                 max_gap_s: float = 3.0,
                 confirm_frames: int = 5) -> None:
        self.enter_radius_mm = max(0.01, float(enter_radius_mm))
        self.exit_radius_mm = max(self.enter_radius_mm,
                                  float(exit_radius_mm))
        self.max_gap_s = max(0.1, float(max_gap_s))
        self.confirm_frames = max(1, int(confirm_frames))
        self._reference = None
        self._start_t = None
        self._last_valid_t = None
        self._dwelling = False
        self._confirm = 0
        self._deviation_mm = 0.0

    def update(self, tip, now: float):
        """更新停留状态；tip 为 None 表示本帧没有有效位姿。"""
        now = float(now)
        if tip is None or len(tip) != 3:
            if (self._last_valid_t is not None
                    and now - self._last_valid_t > self.max_gap_s):
                self.reset()
                return (0.0, False, 0.0)
            return self.peek(now)

        tip = np.asarray(tip, np.float64).reshape(3)
        self._last_valid_t = now
        if self._reference is None:
            self._reference = tip.copy()
            self._start_t = None
            self._dwelling = False
            self._confirm = 0
            self._deviation_mm = 0.0
            return (0.0, False, 0.0)

        self._deviation_mm = float(np.linalg.norm(tip - self._reference))
        if self._deviation_mm > self.exit_radius_mm:
            self._reference = tip.copy()
            self._start_t = None
            self._dwelling = False
            self._confirm = 0
            return (0.0, False, self._deviation_mm)

        if self._deviation_mm <= self.enter_radius_mm:
            if self._start_t is None:
                self._start_t = now
            if not self._dwelling:
                self._confirm += 1
                if self._confirm >= self.confirm_frames:
                    self._dwelling = True
        else:
            # 进入/退出半径之间：保持已确认的 dwell，不回零。
            self._confirm = 0
        return self.peek(now)

    def peek(self, now: float):
        """只读当前状态，不更新参考点（用于丢帧期间继续显示/记录）。"""
        seconds = (max(0.0, float(now) - self._start_t)
                   if self._dwelling and self._start_t is not None else 0.0)
        return (seconds, self._dwelling, self._deviation_mm)

    def reset(self) -> None:
        self._reference = None
        self._start_t = None
        self._last_valid_t = None
        self._dwelling = False
        self._confirm = 0
        self._deviation_mm = 0.0


@dataclass
class CornerObservation:
    """一个角点的 3D 物体坐标与当前帧 2D 观测（用于静止多帧联合优化）。"""
    marker_id: int
    object_point: tuple
    image_point: tuple


@dataclass
class PoseSample:
    rvec: np.ndarray
    tvec: np.ndarray
    rotation: np.ndarray
    local_bottom_mm: tuple
    joint_rms_px: float
    used_count: int
    min_edge_px: float
    geometry_valid: bool = True
    timestamp: float = 0.0
    corner_observations: list = field(default_factory=list)


@dataclass
class StabilizedPose:
    rvec: np.ndarray
    tvec: np.ndarray
    rotation: np.ndarray
    bottom_camera_mm: np.ndarray
    bottom_px: tuple
    marker_center_px: tuple
    joint_rms_px: float
    used_count: int
    min_edge_px: float
    samples: int
    translation_std_mm: float
    rotation_std_deg: float
    is_stable: bool
    used_corner_window: bool = False
    # ---- C# v3：尖端停留（打扭力时机身 roll 不打断） ----
    tip_dwell_s: float = 0.0
    tip_stable: bool = False
    tip_dev_mm: float = 0.0


@dataclass
class _BoardSolve:
    rvec: np.ndarray
    tvec: np.ndarray
    rotation: np.ndarray
    rms: float
    residuals: list


class PoseStabilizer:
    """多帧稳定：中值平移 + 四元数平均旋转；静止时做多帧角点级联合优化。

    C# v2：
    - 按“速度/角速度”判断运动，带迟滞（运动确认 2 帧、静止确认 10 帧）；
    - 运动时只用最近 3 帧输出，避免中值窗口拖尾；
    - 静止时把最近 0.5s 的角点观测堆起来做一次 solvePnP，噪声按 √N 下降；
    - 无样本宽限期 0.8s，旧样本 1.5s 过期；
    - 输出死区 0.8mm / 0.4°，且只在静止时冻结。

    C# v3：
    - 尖端平移与整机旋转分开判断：只有 roll 时仍算尖端静止、稳定；
    - 稳定性/大跳变/Board 连续性只看“工具轴倾角”，不看 roll；
    - 尖端停留计时（TipDwellTracker），打扭力时 roll 不打断。
    """

    def __init__(self, intrinsics: Intrinsics, window: int = 10,
                 min_samples: int = 5, max_t_std_mm: float = 2.0,
                 max_r_std_deg: float = 1.0, max_joint_rms_px: float = 3.0,
                 required_markers: int = 1,
                 motion_reset_mm: float = 10.0,
                 motion_reset_deg: float = 5.0,
                 motion_confirm: int = 2,
                 deadband_mm: float = 0.8,
                 deadband_deg: float = 0.4,
                 motion_speed_mm_s: float = 40.0,
                 motion_rot_deg_s: float = 20.0,
                 static_confirm: int = 10,
                 max_misses: int = 45,
                 miss_grace_s: float = 0.8,
                 max_sample_age_s: float = 1.5,
                 corner_window_s: float = 0.5,
                 min_corner_obs: int = 12,
                 min_corner_samples: int = 3,
                 dwell_enter_mm: float = 1.5,
                 dwell_exit_mm: float = 3.0,
                 dwell_gap_s: float = 3.0,
                 dwell_confirm: int = 5) -> None:
        self.intr = intrinsics
        self.window = max(2, min(120, int(window)))
        self.min_samples = max(1, min(self.window, int(min_samples)))
        self.max_t_std_mm = max(0.01, float(max_t_std_mm))
        self.max_r_std_deg = max(0.01, float(max_r_std_deg))
        self.max_joint_rms_px = max(0.1, float(max_joint_rms_px))
        self.required_markers = max(1, int(required_markers))
        self.motion_reset_mm = max(0.1, float(motion_reset_mm))
        self.motion_reset_deg = max(0.1, float(motion_reset_deg))
        self.motion_confirm = max(1, int(motion_confirm))
        self.deadband_mm = max(0.0, float(deadband_mm))
        self.deadband_deg = max(0.0, float(deadband_deg))
        self.motion_speed_mm_s = max(0.1, float(motion_speed_mm_s))
        self.motion_rot_deg_s = max(0.1, float(motion_rot_deg_s))
        self.static_confirm = max(1, int(static_confirm))
        self.max_misses = max(1, int(max_misses))
        self.miss_grace_s = max(0.1, float(miss_grace_s))
        self.max_sample_age_s = max(0.2, float(max_sample_age_s))
        self.corner_window_s = max(0.1, float(corner_window_s))
        self.min_corner_obs = max(4, int(min_corner_obs))
        self.min_corner_samples = max(1, int(min_corner_samples))
        self._samples: list = []
        self._misses = 0
        self._large_motion = 0
        self._tip_motion_frames = 0
        self._tip_static_frames = self.static_confirm
        self._tip_moving = False
        self._rotation_motion_frames = 0
        self._rotation_static_frames = self.static_confirm
        self._rotating = False
        self._last_valid_t = 0.0
        self._tip_dwell = TipDwellTracker(
            dwell_enter_mm, dwell_exit_mm, dwell_gap_s, dwell_confirm)
        self._last_out_rvec = None
        self._last_out_tvec = None
        self._last_out_rotation = None

    @property
    def tip_dwell_s(self) -> float:
        return self._tip_dwell.peek(time.monotonic())[0]

    @property
    def is_tip_stable(self) -> bool:
        return self._tip_dwell.peek(time.monotonic())[1]

    @property
    def tip_dev_mm(self) -> float:
        return self._tip_dwell.peek(time.monotonic())[2]

    @property
    def sample_count(self) -> int:
        self._prune_stale(time.monotonic())
        return len(self._samples)

    def reset(self) -> None:
        self._samples = []
        self._misses = 0
        self._large_motion = 0
        self._tip_motion_frames = 0
        self._tip_static_frames = self.static_confirm
        self._tip_moving = False
        self._rotation_motion_frames = 0
        self._rotation_static_frames = self.static_confirm
        self._rotating = False
        self._last_valid_t = 0.0
        self._tip_dwell.reset()
        self._last_out_rvec = None
        self._last_out_tvec = None
        self._last_out_rotation = None

    def _clear_samples(self) -> None:
        """只清空位姿滤波缓冲，不清空尖端 dwell（空档由 dwell 自己判断）。"""
        self._samples = []
        self._large_motion = 0
        self._tip_motion_frames = 0
        self._tip_static_frames = self.static_confirm
        self._tip_moving = False
        self._rotation_motion_frames = 0
        self._rotation_static_frames = self.static_confirm
        self._rotating = False
        self._last_out_rvec = None
        self._last_out_tvec = None
        self._last_out_rotation = None

    def mark_miss(self, now: float | None = None) -> None:
        """当前帧没有可用样本；以最后一次有效样本时间为准，超过宽限才清空。"""
        now = time.monotonic() if now is None else float(now)
        self._misses += 1
        self._prune_stale(now)
        # dwell 独立处理空档：短暂/较长丢帧都保持计时，只有 > gap 才重置。
        self._tip_dwell.update(None, now)
        if (self._last_valid_t > 0.0
                and now - self._last_valid_t > self.miss_grace_s):
            self._clear_samples()
            return
        if self._last_valid_t <= 0.0 and self._misses >= self.max_misses:
            self._clear_samples()

    def add(self, sample: PoseSample, min_edge_px: float):
        now = float(sample.timestamp) if sample.timestamp else time.monotonic()
        self._prune_stale(now)
        if (not sample.geometry_valid
                or sample.used_count < self.required_markers
                or not math.isfinite(sample.joint_rms_px)
                or sample.joint_rms_px > self.max_joint_rms_px
                or sample.min_edge_px < min_edge_px):
            self.mark_miss(now)
            return None
        self._misses = 0
        self._last_valid_t = now

        if self._samples:
            last = self._samples[-1]
            dt = max(1e-3, now - float(last.timestamp))
            dt_mm = float(np.linalg.norm(
                np.asarray(sample.tvec).ravel()
                - np.asarray(last.tvec).ravel()))
            dr = _axis_tilt_deg(sample.rotation, last.rotation)
            # 时间归一化：同样 10mm，33ms 内是跳变，1s 内是真实移动。
            # 只看尖端平移和轴倾角；绕工具轴的 roll 不触发清空。
            allowed_t = max(self.motion_reset_mm, 400.0 * dt)
            allowed_r = max(self.motion_reset_deg, 120.0 * dt)
            if dt_mm > allowed_t or dr > allowed_r:
                self._large_motion += 1
                if self._large_motion >= self.motion_confirm:
                    self._samples = []
                    self._large_motion = 0
            else:
                self._large_motion = 0

        self._samples.append(sample)
        while len(self._samples) > self.window:
            self._samples.pop(0)
        self._prune_stale(now)
        if not self._samples:
            return None

        self._update_motion_state()
        # 平移只看尖端：尖端静止时即使机身 roll，也用完整窗口平滑 t。
        output = self._samples
        if self._tip_moving and len(self._samples) > 3:
            output = self._samples[-3:]

        corner_window = None
        # 角点窗口需要完整姿态静止（含 roll），否则多帧角点不属于同一姿态。
        if (not self._tip_moving
                and not self._rotating
                and len(self._samples) >= self.min_corner_samples):
            corner_window = self._solve_corner_window(now)

        if corner_window is not None:
            rvec, tvec, rotation, cw_rms = corner_window
            rvec = np.asarray(rvec, np.float64).reshape(3, 1)
            tvec = np.asarray(tvec, np.float64).reshape(3)
            used_corner_window = True
        else:
            tvec = np.median(np.asarray(
                [np.asarray(s.tvec).ravel() for s in output]), axis=0)
            if self._rotating:
                # roll 期间不要对多个不同 roll 的姿态做平均；直接用最新完整姿态。
                rotation = np.asarray(self._samples[-1].rotation, np.float64)
            else:
                latest = self._samples[-1]
                rot_samples = [
                    s for s in self._samples
                    if _rot_angle_deg(s.rotation, latest.rotation) <= 2.0]
                if len(rot_samples) < 2:
                    rot_samples = [latest]
                rotation = _mean_rotation(rot_samples)
            rvec = cv2.Rodrigues(rotation)[0].reshape(3, 1)
            cw_rms = float("nan")
            used_corner_window = False

        t_std = float(np.sqrt(np.mean(np.sum(
            (np.asarray([np.asarray(s.tvec).ravel()
                         for s in self._samples]) - tvec) ** 2, axis=1))))
        # 轴倾角 RMS：绕工具轴的 roll 不贡献，所以纯 roll 仍算稳定。
        r_std = float(np.sqrt(np.mean(
            [_axis_tilt_deg(s.rotation, rotation) ** 2
             for s in self._samples])))
        joint_rms = (float(cw_rms) if used_corner_window
                     else float(np.median([s.joint_rms_px
                                           for s in self._samples])))
        used_count = min(s.used_count for s in self._samples)
        min_edge = min(s.min_edge_px for s in self._samples)

        freeze = (not self._tip_moving
                  and not self._rotating
                  and self._last_out_rvec is not None
                  and self._last_out_tvec is not None
                  and self._last_out_rotation is not None
                  and float(np.linalg.norm(tvec - self._last_out_tvec))
                  <= self.deadband_mm
                  and _rot_angle_deg(rotation, self._last_out_rotation)
                  <= self.deadband_deg)
        if freeze:
            rotation = self._last_out_rotation
            tvec = self._last_out_tvec
            rvec = self._last_out_rvec
        else:
            rvec = np.asarray(rvec, np.float64).reshape(3, 1)
            self._last_out_rvec = rvec.copy()
            self._last_out_tvec = np.asarray(tvec, np.float64).copy()
            self._last_out_rotation = np.asarray(rotation, np.float64).copy()

        local = np.asarray(sample.local_bottom_mm, np.float64).reshape(3)
        bottom_cam = rotation @ local + np.asarray(tvec).ravel()
        pts, _ = cv2.projectPoints(
            np.asarray([np.zeros(3), local], np.float32).reshape(-1, 1, 3),
            np.asarray(rvec, np.float64).reshape(3, 1),
            np.asarray(tvec, np.float64).reshape(3, 1),
            self.intr.matrix(), self.intr.dist())
        pts = pts.reshape(-1, 2)
        dwell = self._tip_dwell.update(np.asarray(tvec).ravel(), now)
        # 尖端稳定只看平移 + 工具轴倾角；绕工具轴的 roll 不参与。
        is_stable = bool(
            not self._tip_moving
            and len(self._samples) >= self.min_samples
            and t_std <= self.max_t_std_mm
            and r_std <= self.max_r_std_deg
            and joint_rms <= self.max_joint_rms_px
            and used_count >= self.required_markers)
        return StabilizedPose(
            rvec=np.asarray(rvec, np.float64).reshape(3, 1),
            tvec=np.asarray(tvec, np.float64).reshape(3),
            rotation=np.asarray(rotation, np.float64),
            bottom_camera_mm=np.asarray(bottom_cam, np.float64),
            bottom_px=(float(pts[1, 0]), float(pts[1, 1])),
            marker_center_px=(float(pts[0, 0]), float(pts[0, 1])),
            joint_rms_px=joint_rms, used_count=int(used_count),
            min_edge_px=float(min_edge), samples=len(self._samples),
            translation_std_mm=t_std, rotation_std_deg=r_std,
            is_stable=is_stable, used_corner_window=used_corner_window,
            tip_dwell_s=float(dwell[0]), tip_stable=bool(dwell[1]),
            tip_dev_mm=float(dwell[2]))

    # ------------------------------------------------------------ 内部
    def _prune_stale(self, now: float) -> None:
        if not self._samples:
            return
        cutoff = now - self.max_sample_age_s
        self._samples = [s for s in self._samples
                         if float(s.timestamp) >= cutoff]

    def _update_motion_state(self) -> None:
        """用最近两帧估计速度，分别用滞回切换“尖端运动/整机旋转”。"""
        if len(self._samples) < 2:
            self._tip_moving = False
            self._rotating = False
            self._tip_motion_frames = 0
            self._rotation_motion_frames = 0
            self._tip_static_frames = self.static_confirm
            self._rotation_static_frames = self.static_confirm
            return
        last = self._samples[-1]
        previous = self._samples[-2]
        dt = max(1.0 / 120.0,
                 float(last.timestamp) - float(previous.timestamp))
        tip_speed = float(np.linalg.norm(
            np.asarray(last.tvec).ravel()
            - np.asarray(previous.tvec).ravel())) / dt
        # 完整旋转速率（含 roll），只用于判断角点窗口是否还共享同一姿态。
        full_rate = _rot_angle_deg(last.rotation, previous.rotation) / dt
        self._update_tip_motion(tip_speed)
        self._update_rotation_motion(full_rate)

    def _update_tip_motion(self, speed: float) -> None:
        if speed > self.motion_speed_mm_s:
            self._tip_motion_frames = min(self._tip_motion_frames + 1, 5)
            self._tip_static_frames = 0
            if self._tip_motion_frames >= self.motion_confirm:
                self._tip_moving = True
        else:
            self._tip_motion_frames = max(0, self._tip_motion_frames - 1)
            self._tip_static_frames = min(self._tip_static_frames + 1,
                                          self.static_confirm)
            if (self._tip_static_frames >= self.static_confirm
                    and self._tip_motion_frames == 0):
                self._tip_moving = False

    def _update_rotation_motion(self, rate: float) -> None:
        """这里用完整旋转速率（含 roll）；尖端稳定/停留判定不用这个值。"""
        if rate > self.motion_rot_deg_s:
            self._rotation_motion_frames = min(
                self._rotation_motion_frames + 1, 5)
            self._rotation_static_frames = 0
            if self._rotation_motion_frames >= self.motion_confirm:
                self._rotating = True
        else:
            self._rotation_motion_frames = max(
                0, self._rotation_motion_frames - 1)
            self._rotation_static_frames = min(
                self._rotation_static_frames + 1, self.static_confirm)
            if (self._rotation_static_frames >= self.static_confirm
                    and self._rotation_motion_frames == 0):
                self._rotating = False

    def _solve_corner_window(self, now: float):
        """把最近 0.5s 的角点观测堆在一起，求解一个共享位姿。"""
        observations = []
        sample_count = 0
        latest = self._samples[-1]
        for sample in reversed(self._samples):
            if not sample.corner_observations:
                continue
            if now - float(sample.timestamp) > self.corner_window_s:
                continue
            # P3 是“同一姿态”的多帧角点联合；窗口里混着 roll 前后的姿态必须排除。
            if (_rot_angle_deg(sample.rotation, latest.rotation) > 2.0
                    or float(np.linalg.norm(
                        np.asarray(sample.tvec).ravel()
                        - np.asarray(latest.tvec).ravel())) > 2.0):
                continue
            observations.extend(sample.corner_observations)
            sample_count += 1
        if (sample_count < self.min_corner_samples
                or len(observations) < self.min_corner_obs):
            return None
        init = (self._last_out_rvec if self._last_out_rvec is not None
                else self._samples[-1].rvec,
                self._last_out_tvec if self._last_out_tvec is not None
                else self._samples[-1].tvec)
        solved = self._solve_observations(observations, init)
        if solved is None:
            return None
        rvec, tvec, rotation, rms, residuals = solved
        max_rms = max(2.0, self.max_joint_rms_px)
        if rms > max_rms:
            return None
        threshold = _corner_residual_threshold(residuals)
        inliers = [o for o, r in zip(observations, residuals)
                   if r <= threshold]
        if len(inliers) < len(observations) \
                and len(inliers) >= self.min_corner_obs:
            solved2 = self._solve_observations(inliers,
                                               (rvec, tvec))
            if solved2 is not None and solved2[3] <= max_rms:
                rvec, tvec, rotation, rms, _ = solved2
        return rvec, tvec, rotation, rms

    def _solve_observations(self, observations: list, init=None):
        if len(observations) < 4:
            return None
        obj = np.asarray([o.object_point for o in observations], np.float32)
        img = np.asarray([o.image_point for o in observations], np.float64)
        rvec = np.zeros((3, 1), np.float64)
        tvec = np.zeros((3, 1), np.float64)
        use_guess = init is not None
        if init is not None:
            rvec = np.asarray(init[0], np.float64).reshape(3, 1).copy()
            tvec = np.asarray(init[1], np.float64).reshape(3, 1).copy()
        try:
            ok, rvec, tvec = cv2.solvePnP(
                obj, img, self.intr.matrix(), self.intr.dist(),
                rvec, tvec, use_guess, cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            return None
        if not ok:
            return None
        rvec = np.asarray(rvec, np.float64).reshape(3, 1)
        tvec = np.asarray(tvec, np.float64).reshape(3, 1)
        if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
            return None
        if float(tvec[2, 0]) <= 0:
            return None
        rotation = cv2.Rodrigues(rvec)[0]
        projected, _ = cv2.projectPoints(
            obj, rvec, tvec, self.intr.matrix(), self.intr.dist())
        projected = projected.reshape(-1, 2)
        residuals = np.linalg.norm(projected - img, axis=1)
        rms = float(np.sqrt(np.mean(residuals ** 2)))
        return rvec, tvec, rotation, rms, residuals.tolist()


def _corner_residual_threshold(residuals: list) -> float:
    if not residuals:
        return 0.0
    arr = np.asarray(residuals, np.float64)
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    return max(2.0, median + 3.0 * 1.4826 * mad)


class _CornerSmoother:
    """每个标记 4 个角点的短时中值（与 C# MarkerTemporalSmoother 一致）。

    只在“角点基本没动”时保留历史；位移超过 max(2px, 边长 4%) 立即丢弃，
    避免真实运动被拖影。光流跟踪帧不做中值（本身已逐帧连续）。
    """

    def __init__(self, enabled: bool = True, history: int = 7,
                 max_age_s: float = 1.5, max_tracks: int = 12) -> None:
        self.enabled = bool(enabled)
        self.history = max(1, int(history))
        self.max_age_s = max(0.1, float(max_age_s))
        self.max_tracks = max(1, int(max_tracks))
        self._tracks: dict = {}

    def reset(self) -> None:
        self._tracks = {}

    def apply(self, markers: list, now: float) -> list:
        if not self.enabled:
            return markers
        out = []
        for marker in markers:
            corners = np.asarray(marker.corners, np.float32).reshape(4, 2)
            if getattr(marker, "is_tracked", False):
                self._tracks[int(marker.id)] = (corners.copy()[None, ...], now)
                out.append(marker)
                continue
            track = self._tracks.get(int(marker.id))
            if (track is not None
                    and now - track[1] <= self.max_age_s
                    and _max_corner_disp(corners, track[0])
                    <= max(2.0, marker.edge_avg_px * 0.04)):
                hist = np.asarray(track[0], np.float32)
                if hist.ndim == 2:
                    hist = hist[None, ...]
                hist = np.concatenate([hist, corners[None, ...]], axis=0)
                if len(hist) > self.history:
                    hist = hist[-self.history:]
                self._tracks[int(marker.id)] = (hist, now)
                out.append(_median_marker(marker.id, hist))
            else:
                self._tracks[int(marker.id)] = (corners.copy()[None, ...], now)
                out.append(marker)
        # 过期与数量上限
        stale = [mid for mid, (_, ts) in self._tracks.items()
                 if now - ts > self.max_age_s]
        for mid in stale:
            self._tracks.pop(mid, None)
        if len(self._tracks) > self.max_tracks:
            keep = sorted(self._tracks.items(), key=lambda kv: -kv[1][1])
            self._tracks = dict(keep[:self.max_tracks])
        return out


def _max_corner_disp(a: np.ndarray, b: np.ndarray) -> float:
    """a 为 (4,2)，b 为 (N,4,2)；返回与最后一帧的最大角点位移。"""
    b = np.asarray(b, np.float32)
    last = b[-1] if b.ndim == 3 else b
    return float(np.max(np.linalg.norm(np.asarray(a) - last, axis=1)))


def _median_marker(marker_id: int, history: np.ndarray) -> DetectedMarker:
    hist = np.asarray(history, np.float32)
    corners = np.median(hist, axis=0).astype(np.float32)
    edges = [float(np.linalg.norm(corners[(i + 1) % 4] - corners[i]))
             for i in range(4)]
    return DetectedMarker(
        id=int(marker_id), corners=corners,
        edge_avg_px=float(np.mean(edges)), edge_min_px=float(min(edges)),
        edge_max_px=float(max(edges)),
        center=(float(corners[:, 0].mean()), float(corners[:, 1].mean())),
        is_tracked=False)


def _marker_from_corners(marker_id: int, corners, is_tracked: bool = False):
    pts = np.asarray(corners, np.float32).reshape(4, 2)
    edges = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
    return DetectedMarker(
        id=int(marker_id), corners=pts,
        edge_avg_px=float(np.mean(edges)), edge_min_px=float(min(edges)),
        edge_max_px=float(max(edges)),
        center=(float(pts[:, 0].mean()), float(pts[:, 1].mean())),
        is_tracked=bool(is_tracked))


def _has_dark_border(gray: np.ndarray, corners) -> bool:
    """光流跟踪校验：标记外圈仍是黑边框（防止跟到背景）。"""
    size = 64
    dst = np.float32([[0, 0], [size - 1, 0],
                      [size - 1, size - 1], [0, size - 1]])
    try:
        mat = cv2.getPerspectiveTransform(
            np.asarray(corners, np.float32).reshape(4, 2), dst)
        warped = cv2.warpPerspective(gray, mat, (size, size),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        return True
    band = max(2, size // 8)
    regions = (warped[0:band, :], warped[size - band:size, :],
               warped[:, 0:band], warped[:, size - band:size])
    mean = float(np.mean([float(r.mean()) for r in regions]))
    return mean < 150.0


def _axis_from_pose(rotation: np.ndarray, tvec, intr: Intrinsics,
                    tip_offset_mm: float, tip_px=None, center_px=None):
    """由位姿算 2D 轴向（指向工具工作端）。"""
    if (abs(tip_offset_mm) > 1e-6 and tip_px is not None
            and center_px is not None):
        return _unit(np.asarray(tip_px, np.float64)
                     - np.asarray(center_px, np.float64))
    t = np.asarray(tvec, np.float64).reshape(3)
    axis_cam = np.asarray(rotation, np.float64) @ np.array([0.0, 0.0, -50.0]) + t
    r0 = np.zeros((3, 1), np.float64)
    t0 = np.zeros((3, 1), np.float64)
    pts, _ = cv2.projectPoints(
        np.asarray([t, axis_cam], np.float32).reshape(-1, 1, 3),
        r0, t0, intr.matrix(), intr.dist())
    pts = pts.reshape(-1, 2)
    return _unit(pts[1] - pts[0])


class _MarkerGate:
    """Board 标记多帧确认：命中累计、丢失衰减。

    只有累计分 >= required_hits 且本帧确实检测到的标记才进入联合解/输出，
    避免单帧误检或移开后残留光流鬼影。
    """

    def __init__(self, max_score: int = 3) -> None:
        self.max_score = max(1, int(max_score))
        self._score: dict = {}

    def filter(self, markers: list, required_hits: int = 2) -> list:
        required = max(1, int(required_hits))
        present = set()
        out = []
        for marker in markers:
            mid = int(marker.id)
            present.add(mid)
            score = min(self._score.get(mid, 0) + 1, self.max_score)
            self._score[mid] = score
            if score >= required:
                out.append(marker)
        for mid in list(self._score.keys()):
            if mid in present:
                continue
            score = self._score[mid] - 1
            if score <= 0:
                self._score.pop(mid, None)
            else:
                self._score[mid] = score
        return out

    def reset(self) -> None:
        self._score = {}


# --------------------------------------------------------------------- 检测器
def _detector_parameters(relaxed: bool = False):
    p = cv2.aruco.DetectorParameters()
    # 与 C# 版一致：允许小标记、亚像素角点、透视去畸变 4px/cell。
    p.adaptiveThreshWinSizeMin = 3
    p.adaptiveThreshWinSizeMax = 31 if relaxed else 23
    p.adaptiveThreshWinSizeStep = 10
    p.adaptiveThreshConstant = 7
    p.minMarkerPerimeterRate = 0.005 if relaxed else 0.01
    p.maxMarkerPerimeterRate = 4.0
    p.polygonalApproxAccuracyRate = 0.06 if relaxed else 0.03
    p.minCornerDistanceRate = 0.05
    p.minDistanceToBorder = 2
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 7 if relaxed else 5
    p.cornerRefinementMaxIterations = 60 if relaxed else 50
    p.cornerRefinementMinAccuracy = 0.005 if relaxed else 0.01
    p.markerBorderBits = 1
    p.perspectiveRemovePixelPerCell = 4
    p.perspectiveRemoveIgnoredMarginPerCell = 0.13
    p.maxErroneousBitsInBorderRate = 0.35
    p.errorCorrectionRate = 0.6
    p.detectInvertedMarker = False
    if hasattr(p, "useAruco3Detection"):
        p.useAruco3Detection = False
    return p


class _ArucoBackend:
    """OpenCV 4.7+ 的 ArucoDetector，4.6 回退到旧 detectMarkers。"""

    def __init__(self, dictionary, relaxed: bool = False,
                 min_perimeter_rate: float | None = None) -> None:
        self.dictionary = dictionary
        self.params = _detector_parameters(relaxed)
        if min_perimeter_rate is not None:
            # 让 ROI / 降采样搜索能按“输入图最大边”重新标定最小周长，
            # 否则全图用的 0.01 在小 ROI 里只相当于几像素，噪声轮廓
            # 会成批进入候选，单帧耗时从几毫秒涨到几百毫秒。
            self.params.minMarkerPerimeterRate = max(
                float(self.params.minMarkerPerimeterRate),
                float(min_perimeter_rate))
        self._detector = None
        if hasattr(cv2.aruco, "ArucoDetector"):
            try:
                self._detector = cv2.aruco.ArucoDetector(dictionary, self.params)
            except Exception:                         # noqa: BLE001
                self._detector = None

    def detect(self, gray: np.ndarray):
        if self._detector is not None:
            corners, ids, rejected = self._detector.detectMarkers(gray)
        else:
            corners, ids, rejected = cv2.aruco.detectMarkers(
                gray, self.dictionary, parameters=self.params)
        return corners or [], ids, rejected or []


# --------------------------------------------------------------------- 定位器
_DEFAULTS = {
    "enable": False,
    "role": "shadow",          # shadow / gate / primary
    "pose": "single",          # single / board
    "tool": "vacuum",
    "family": DEFAULT_FAMILY,
    "id": 0,
    "edge_mm": 0.0,
    "tip_offset_mm": 0.0,
    "board_file": "",
    "min_edge_px": 20.0,
    "max_reproj_px": 2.0,
    "lost_frames": 10,
    "fallback_after": 15,
    "conf_min": 0.35,
    "apply_to": ["dust_coverage"],
    "intrinsics": "",
    "hfov_deg": 60.0,
    # ---- 分级调度：真实 1080p 全图检测 30ms+，不能每帧全图 ----
    "roi_margin_px": 80.0,     # 锁定后搜索框在标记外扩的余量
    "roi_min_px": 240,         # 搜索框最小边长
    "roi_max_px": 560,         # 搜索框最大边长（限制多码并集膨胀，防 ROI 变全图）
    "roi_miss_limit": 2,       # ROI 连续丢失多少帧后转全图搜索
    "search_scale": 0.4,       # 未锁定时全图搜索降采样倍率（小标记自动退全分辨率）
    "search_stride": 5,        # 未锁定时每 N 帧做一次全图搜索
    "slow_search_stride": 15,  # 长时间没看到标记后放慢搜索
    "fast_search_frames": 60,  # 连续丢失多少帧后转入慢搜索
    "refine": True,            # 降采样搜索后在全分辨率小 ROI 精修角点
    # 角点噪声会被“标记→尖端”的杠杆放大（单标记尤其明显）：
    # 稳定器负责静止段，alpha-β 尖端滤波负责运动段（两者叠加）。
    "tip_filter_alpha": 0.30,
    "tip_filter_beta": 0.08,
    "tip_jump_reset_px": 120.0,  # 单帧跳变超过此值视为重捕获，直接重置滤波器
    "axis_filter": True,
    # ---- C# v2：检测稳定性 ----
    # corner_smooth: None=自动（single 关、board 开）。单标记缓慢移动时
    # 角点中值会滞后 1~2 帧，180mm 杠杆下反而增大尖端误差；尖端 alpha-β
    # 滤波更适合运动段，稳定器负责静止段。
    "corner_smooth": None,
    "corner_history": 7,
    "fallback_detector": True,  # 主检测器漏检时用放宽参数再跑一次
    "optical_flow": True,       # 解码失败时用 LK 跟踪角点（TRACKING）
    "zoom_retry": True,         # 在上一帧位置附近放大重试
    "heavy_retry_s": 0.5,       # 放宽检测/放大重试的最小间隔（秒），避免每帧叠加
    "frame_budget_ms": 30.0,    # 单帧标记定位预算；超出后本帧不再做其它重试
    "hold_seconds": 0.3,        # 短时保持上限（秒）
    "board_min_markers": 2,     # Board 至少需要几个标记
    "board_confirm_hits": 2,    # Board 标记需要连续命中几帧才纳入（0=关闭）
    "search_roi": [],           # 可选 [x,y,w,h]（原图像素），限制全图搜索范围
    "pose_continuity": True,    # 用上一帧位姿作初值并延续镜像分支
    "continuity_max_age_s": 0.6,
    # ---- 多帧稳定输出（PoseStabilizer）----
    "stable_enabled": True,
    "stable_window": 10,
    "stable_min_samples": 5,
    "stable_max_t_std_mm": 2.0,
    "stable_max_r_std_deg": 1.0,
    "stable_max_rms_px": 3.0,
    "stable_motion_reset_mm": 10.0,
    "stable_motion_reset_deg": 5.0,
    "stable_motion_confirm": 2,
    "stable_deadband_mm": 0.8,
    "stable_deadband_deg": 0.4,
    # C# v2 静止多帧角点级联合优化
    "stable_corner_window": True,
    "stable_corner_window_s": 0.5,
    "stable_min_corner_obs": 12,
    "stable_min_corner_samples": 3,
    "stable_motion_speed_mm_s": 40.0,
    "stable_motion_rot_deg_s": 20.0,
    "stable_static_confirm": 10,
    "stable_miss_grace_s": 0.8,
    "stable_max_sample_age_s": 1.5,
    "require_stable": False,    # True=只有 stable=YES 才 ok（门控更严）
}
_ROLES = ("off", "shadow", "gate", "primary")


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on", "是")
    return bool(value)


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


class MarkerToolLocalizer:
    """标记检测 + 位姿 + 尖端 + 丢失保持。

    每帧调用 :meth:`locate`；``ok`` 表示可以用于门控/判定，``tip_px`` 为原始帧坐标。
    """

    def __init__(self, settings: dict | None = None,
                 frame_size: tuple | None = None,
                 input_scale: float = 1.0) -> None:
        raw = dict(_DEFAULTS)
        raw.update({k: v for k, v in (settings or {}).items() if v is not None})
        self.settings = raw
        self.role = str(raw.get("role") or "shadow").strip().lower()
        if self.role not in _ROLES:
            self.role = "shadow"
        self.pose_mode = str(raw.get("pose") or "single").strip().lower()
        if self.pose_mode not in ("single", "board"):
            self.pose_mode = "single"
        self.tool = str(raw.get("tool") or "")
        self.family = family_key(str(raw.get("family") or DEFAULT_FAMILY))
        self.target_id = int(raw.get("id") or 0)
        self.edge_mm = float(raw.get("edge_mm") or 0.0)
        self.tip_offset_mm = float(raw.get("tip_offset_mm") or 0.0)
        self.min_edge_px = float(raw.get("min_edge_px") or 20.0)
        self.max_reproj_px = float(raw.get("max_reproj_px") or 2.0)
        self.hold_frames = max(0, int(raw.get("lost_frames") or 0))
        self.fallback_after = max(self.hold_frames,
                                  int(raw.get("fallback_after")
                                      or self.hold_frames or 0))
        self.conf_min = float(raw.get("conf_min") or 0.35)
        self.apply_to = set(_as_list(raw.get("apply_to")))
        self.roi_margin_px = float(raw.get("roi_margin_px") or 80.0)
        self.roi_min_px = max(64, int(raw.get("roi_min_px") or 240))
        self.roi_max_px = max(self.roi_min_px,
                              int(raw.get("roi_max_px") or 560))
        self.roi_miss_limit = max(1, int(raw.get("roi_miss_limit") or 2))
        self.search_scale = float(raw.get("search_scale") or 0.5)
        self.search_stride = max(1, int(raw.get("search_stride") or 3))
        self.slow_search_stride = max(self.search_stride,
                                      int(raw.get("slow_search_stride") or 10))
        self.fast_search_frames = max(0, int(raw.get("fast_search_frames") or 60))
        self.refine = _as_bool(raw.get("refine"), True)
        self.tip_filter_alpha = float(raw.get("tip_filter_alpha")
                                      if raw.get("tip_filter_alpha") is not None
                                      else 0.30)
        self.tip_filter_alpha = float(np.clip(self.tip_filter_alpha, 0.05, 1.0))
        self.tip_filter_beta = float(raw.get("tip_filter_beta")
                                     if raw.get("tip_filter_beta") is not None
                                     else 0.08)
        self.tip_filter_beta = float(np.clip(self.tip_filter_beta, 0.0, 1.0))
        self.tip_jump_reset_px = float(raw.get("tip_jump_reset_px")
                                       if raw.get("tip_jump_reset_px") is not None
                                       else 120.0)
        self.axis_filter = _as_bool(raw.get("axis_filter"), True)
        # ---- C# v2：检测稳定性 ----
        smooth_opt = raw.get("corner_smooth")
        self.corner_smooth = ((self.pose_mode == "board")
                              if smooth_opt is None
                              else _as_bool(smooth_opt, True))
        self.corner_history = max(1, int(raw.get("corner_history") or 7))
        self.fallback_detector = _as_bool(raw.get("fallback_detector"), True)
        # Board 模式只认本帧重新解码的角点：LK 跟踪会在标记移开后继续跟，
        # 产生滞留框；ROI 放大重试仍保留（它是重新解码）。
        self.optical_flow = (_as_bool(raw.get("optical_flow"), True)
                             and self.pose_mode != "board")
        self.zoom_retry = _as_bool(raw.get("zoom_retry"), True)
        self.heavy_retry_s = max(
            0.0, float(raw.get("heavy_retry_s")
                       if raw.get("heavy_retry_s") is not None else 0.5))
        self.frame_budget_ms = max(
            5.0, float(raw.get("frame_budget_ms")
                       if raw.get("frame_budget_ms") is not None else 30.0))
        self.hold_seconds = max(0.0, float(raw.get("hold_seconds") or 0.3))
        self.board_min_markers = max(2, int(raw.get("board_min_markers") or 2))
        self.board_confirm_hits = max(
            0, int(raw.get("board_confirm_hits")
                   if raw.get("board_confirm_hits") is not None else 2))
        roi = raw.get("search_roi") or []
        self.search_roi = (tuple(float(v) for v in roi)
                           if isinstance(roi, (list, tuple)) and len(roi) == 4
                           else None)
        self.pose_continuity = _as_bool(raw.get("pose_continuity"), True)
        self.continuity_max_age_s = max(
            0.05, float(raw.get("continuity_max_age_s") or 0.6))
        self.stable_enabled = _as_bool(raw.get("stable_enabled"), True)
        self.stable_window = max(2, int(raw.get("stable_window") or 10))
        self.stable_min_samples = max(1, int(raw.get("stable_min_samples") or 5))
        self.stable_max_t_std_mm = float(
            raw.get("stable_max_t_std_mm") or 2.0)
        self.stable_max_r_std_deg = float(
            raw.get("stable_max_r_std_deg") or 1.0)
        self.stable_max_rms_px = float(raw.get("stable_max_rms_px") or 3.0)
        self.stable_motion_reset_mm = float(
            raw.get("stable_motion_reset_mm") or 10.0)
        self.stable_motion_reset_deg = float(
            raw.get("stable_motion_reset_deg") or 5.0)
        self.stable_motion_confirm = max(
            1, int(raw.get("stable_motion_confirm") or 2))
        self.stable_deadband_mm = float(
            raw.get("stable_deadband_mm")
            if raw.get("stable_deadband_mm") is not None else 0.8)
        self.stable_deadband_deg = float(
            raw.get("stable_deadband_deg")
            if raw.get("stable_deadband_deg") is not None else 0.4)
        self.stable_corner_window = _as_bool(
            raw.get("stable_corner_window"), True)
        self.stable_corner_window_s = max(
            0.1, float(raw.get("stable_corner_window_s") or 0.5))
        self.stable_min_corner_obs = max(
            4, int(raw.get("stable_min_corner_obs") or 12))
        self.stable_min_corner_samples = max(
            1, int(raw.get("stable_min_corner_samples") or 3))
        self.stable_motion_speed_mm_s = float(
            raw.get("stable_motion_speed_mm_s") or 40.0)
        self.stable_motion_rot_deg_s = float(
            raw.get("stable_motion_rot_deg_s") or 20.0)
        self.stable_static_confirm = max(
            1, int(raw.get("stable_static_confirm") or 10))
        self.stable_miss_grace_s = max(
            0.1, float(raw.get("stable_miss_grace_s") or 0.8))
        self.stable_max_sample_age_s = max(
            0.2, float(raw.get("stable_max_sample_age_s") or 1.5))
        self.require_stable = _as_bool(raw.get("require_stable"), False)
        self._filt_p = None
        self._filt_v = None
        self._filt_n = 0
        self._filt_axis = None
        self._smoother = _CornerSmoother(self.corner_smooth,
                                         self.corner_history)
        self._gate = _MarkerGate()
        self._board_last_rvec = None
        self._board_last_tvec = None
        self._board_last_rotation = None
        self._board_last_t = -1e9
        self._board_vel_t = np.zeros(3, np.float64)
        self._board_vel_w = np.zeros(3, np.float64)
        self._board_pending_rvec = None
        self._board_pending_tvec = None
        self._board_pending_rotation = None
        self._board_pending_t = -1e9
        self._board_pending_count = 0
        self._last_intr = None
        self._last_origin_work = None
        self._last_track_box_work = None
        self._stabilizer = None
        self._fallback = None
        self._prev_gray = None
        self._tracks: dict = {}
        self._last_rvec = None
        self._last_tvec = None
        self._last_corners = None
        self._last_pose_t = -1e9
        self._last_edge_mm = 0.0
        self._last_ok_t = -1e9
        self._empty_frames = 0
        self.input_scale = max(1e-6, float(input_scale))
        self._frame_size = (int(frame_size[0]), int(frame_size[1])) \
            if frame_size else None
        self._intr: Intrinsics | None = None
        self._board: ToolBoard | None = None
        self._backend = None
        self._disabled_reason = ""
        self._last_error = ""
        self._last_reason_extra = ""
        self._lost = 0
        self._last_tip = None
        self._last_axis = None
        self._last_pose = None
        self._last_rms = 0.0
        self._last_edge = 0.0
        self._last_ids: list = []
        self._frame_idx = 0
        self._track_box = None            # (x0, y0, x1, y1) 上次检测的包围框
        self._roi_miss = 0
        self._last_search_idx = -10 ** 9
        self._search_alt = 0
        self._last_heavy_t = -1e9
        self._did_search = False          # 本帧是否真的跑了检测（决定是否做画面诊断）
        self._diag: dict = {}             # 最近一次 locate 的搜索路径（故障诊断用）
        self._last_search_gray = None
        self._diag_cache: dict = {}
        self._last_diag_idx = -10 ** 9
        self._load()

    # ------------------------------------------------------------ 初始化
    def _load(self) -> None:
        if self.pose_mode == "board":
            board_file = str(self.settings.get("board_file") or "").strip()
            if not board_file:
                self._disabled_reason = "board 模式未配置 board_file"
                return
            try:
                fam = family_info(self.family)
                self._board = ToolBoard.load(
                    board_file, expected_dictionary=fam["dictionary"])
            except Exception as exc:                  # noqa: BLE001
                self._disabled_reason = f"Board 加载失败：{exc}"
                return
        elif self.edge_mm <= 0:
            self._disabled_reason = "single 模式未设置 edge_mm（卡尺实测标记边长）"
            return
        try:
            fam = family_info(self.family)
            dictionary = _dictionary(fam)
            self._backend = _ArucoBackend(dictionary)
            self._fallback = (_ArucoBackend(dictionary, relaxed=True)
                              if self.fallback_detector else None)
        except Exception as exc:                      # noqa: BLE001
            self._disabled_reason = f"标记字典不可用：{exc}"
            return
        if self._frame_size is not None:
            # 启动时就把内参定下来，便于日志/配置台直接显示来源
            self._ensure_intrinsics((self._frame_size[1], self._frame_size[0]))

    @property
    def enabled(self) -> bool:
        return self._backend is not None and not self._disabled_reason

    @property
    def disabled_reason(self) -> str:
        return self._disabled_reason

    def reset(self) -> None:
        self._lost = 0
        self._last_tip = None
        self._last_axis = None
        self._last_pose = None
        self._last_rms = 0.0
        self._last_edge = 0.0
        self._last_ids = []
        self._track_box = None
        self._roi_miss = 0
        self._last_search_idx = -10 ** 9
        self._search_alt = 0
        self._last_heavy_t = -1e9
        self._did_search = False
        self._last_search_gray = None
        self._diag_cache = {}
        self._last_diag_idx = -10 ** 9
        self._filt_p = None
        self._filt_v = None
        self._filt_n = 0
        self._filt_axis = None
        self._tracks = {}
        self._prev_gray = None
        self._smoother.reset()
        self._gate.reset()
        self._reset_board_continuity()
        if self._stabilizer is not None:
            self._stabilizer.reset()
        self._last_rvec = None
        self._last_tvec = None
        self._last_corners = None
        self._last_pose_t = -1e9
        self._last_edge_mm = 0.0
        self._last_ok_t = -1e9
        self._empty_frames = 0

    def set_intrinsics(self, intr: Intrinsics) -> None:
        """注入内参（自检/离线评测用；正常运行时从 camera.json 或 HFOV 取）。"""
        self._intr = intr
        self._make_stabilizer()

    def _make_stabilizer(self) -> None:
        # input_scale != 1 时位姿/角点在缩放图坐标，而稳定器内参是基准图，语义不一致；
        # 该路径只用于自检/离线缩放，直接关闭稳定器。
        if (not self.stable_enabled or self._intr is None
                or abs(self.input_scale - 1.0) > 1e-6):
            self._stabilizer = None
            return
        required = self.board_min_markers if self.pose_mode == "board" else 1
        min_corner_obs = (self.stable_min_corner_obs
                          if self.stable_corner_window else 10 ** 9)
        self._stabilizer = PoseStabilizer(
            self._intr, self.stable_window, self.stable_min_samples,
            self.stable_max_t_std_mm, self.stable_max_r_std_deg,
            self.stable_max_rms_px, required,
            self.stable_motion_reset_mm, self.stable_motion_reset_deg,
            self.stable_motion_confirm, self.stable_deadband_mm,
            self.stable_deadband_deg,
            motion_speed_mm_s=self.stable_motion_speed_mm_s,
            motion_rot_deg_s=self.stable_motion_rot_deg_s,
            static_confirm=self.stable_static_confirm,
            miss_grace_s=self.stable_miss_grace_s,
            max_sample_age_s=self.stable_max_sample_age_s,
            corner_window_s=self.stable_corner_window_s,
            min_corner_obs=min_corner_obs,
            min_corner_samples=self.stable_min_corner_samples)

    def info(self) -> str:
        if self._disabled_reason:
            return f"标记定位不可用：{self._disabled_reason}"
        fam = family_info(self.family)
        where = (f"Board {Path(self._board.source_path).name}"
                 f"({len(self._board.markers)} 个)" if self._board is not None
                 else f"ID {self.target_id} 边长 {self.edge_mm:g}mm")
        return (f"{fam['display']} {where} · {self.pose_mode} · {self.role}"
                + (f" · {self._intr.info()}" if self._intr is not None else ""))

    def _ensure_intrinsics(self, shape) -> Intrinsics:
        if self._intr is not None:
            return self._intr
        h, w = int(shape[0]), int(shape[1])
        width, height = (self._frame_size if self._frame_size else (w, h))
        path = str(self.settings.get("intrinsics") or "")
        hfov = float(self.settings.get("hfov_deg") or 60.0)
        self._intr = Intrinsics.load(path, width, height, hfov)
        if self._intr.warning:
            print(f"  [marker] {self._intr.warning}")
        self._make_stabilizer()
        return self._intr

    # ------------------------------------------------------------ 主入口
    def locate(self, bgr: np.ndarray, frame_idx: int = 0) -> MarkerLocalization:
        self._frame_idx = int(frame_idx)
        self._last_reason_extra = ""
        self._diag = {"roi": False, "full": False, "zoom": False,
                      "fallback": False, "scale": None, "box_px": None,
                      "full_ms": None, "refine_ms": None, "refine_n": None,
                      "det_ids": []}
        if not self.enabled:
            return MarkerLocalization(state="off", reason=self._disabled_reason)
        if bgr is None or getattr(bgr, "size", 0) == 0:
            return self._lose("空帧")
        intr = self._ensure_intrinsics(bgr.shape)
        if not self._should_search():
            # 没到搜索帧：连灰度转换都不做，避免白白吃掉 2ms/帧
            return self._lose("未检测到标记")
        scale = self.input_scale
        xintr = intr
        work = bgr
        if abs(scale - 1.0) > 1e-6:
            work = cv2.resize(bgr, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)
            xintr = intr.scaled(scale)
        markers = self._detect_near(work)
        if not markers:
            return self._lose(self._last_error or "未检测到标记",
                              self._last_search_gray)

        # 角点短时中值（光流跟踪帧不做中值）
        markers = self._smoother.apply(markers, time.monotonic())
        if self.pose_mode == "board" and self.board_confirm_hits > 0:
            # 单帧误检/闪烁不进入联合解，也不出现移开后的滞留框；
            # 但已经连续锁定后，新转到正面的侧码/顶码不再等两帧，
            # 否则翻转或换面时旧码离开、新码被门控扣住，会瞬间只剩 1 个码。
            required_hits = (1 if self._can_use_board_previous()
                             else self.board_confirm_hits)
            markers = self._gate.filter(markers, required_hits)
            if not markers:
                return self._lose("Board 标记确认中",
                                  self._last_search_gray)
        if self.pose_mode == "board" and self._board is not None:
            pose = self._pose_board(markers, xintr)
        else:
            pose = self._pose_single(markers, xintr, now=time.monotonic())
        if pose is None:
            return self._lose(self._last_reason_extra
                              or "位姿无效或质量不足", self._last_search_gray)

        # ---- 质量门控（edge_px 统一还原到原始帧像素）
        fam = family_info(self.family)
        inv = 1.0 / scale
        min_edge = max(4.0, self.min_edge_px)
        edge_px = float(pose.edge_px) * inv
        if edge_px < min_edge:
            return self._lose(
                f"标记过小（{edge_px:.0f}px < {min_edge:.0f}px，"
                f"{fam['display']}）", self._last_search_gray, pose=pose)
        if not pose.geometry_valid:
            return self._lose("位姿几何异常（t.z<=0 或投影 NaN）", self._last_search_gray, pose=pose)
        if pose.reproj_rms_px > self.max_reproj_px:
            return self._lose(
                f"重投影误差过大（{pose.reproj_rms_px:.2f}px > "
                f"{self.max_reproj_px:.2f}px）", self._last_search_gray, pose=pose)
        conf = _confidence(pose, min_edge)
        if conf < self.conf_min:
            return self._lose(f"置信度不足（{conf:.2f}）", self._last_search_gray, pose=pose)

        # ---- 多帧稳定输出：稳定时用中值/四元数平均后的位姿
        stable = None
        if self._stabilizer is not None:
            local = (0.0, 0.0, -self.tip_offset_mm)
            sample = PoseSample(
                rvec=np.asarray(pose.rvec, np.float64),
                tvec=np.asarray(pose.tvec, np.float64),
                rotation=np.asarray(pose.rotation, np.float64),
                local_bottom_mm=local,
                joint_rms_px=float(pose.reproj_rms_px),
                used_count=len(pose.used_ids),
                min_edge_px=float(pose.edge_px),
                geometry_valid=bool(pose.geometry_valid),
                timestamp=time.monotonic(),
                corner_observations=self._build_corner_observations(
                    pose, markers))
            stable = self._stabilizer.add(sample, min_edge)
        if stable is not None:
            pose.is_stable = bool(stable.is_stable)
            pose.stability_samples = int(stable.samples)
            pose.translation_std_mm = float(stable.translation_std_mm)
            pose.rotation_std_deg = float(stable.rotation_std_deg)
            pose.used_corner_window = bool(stable.used_corner_window)
            pose.tip_dwell_s = float(stable.tip_dwell_s)
            pose.tip_stable = bool(stable.tip_stable)
            pose.tip_dev_mm = float(stable.tip_dev_mm)
            if stable.is_stable:
                # 稳定时才替换；运动中继续用原始位姿，避免拖尾影响门控
                pose.rvec = np.asarray(stable.rvec, np.float64)
                pose.tvec = np.asarray(stable.tvec, np.float64).reshape(3)
                pose.rotation = np.asarray(stable.rotation, np.float64)
                pose.tip_camera_mm = np.asarray(stable.bottom_camera_mm,
                                                np.float64)
                pose.tip_px = tuple(stable.bottom_px)
                pose.marker_center_px = tuple(stable.marker_center_px)
                pose.axis_px = _axis_from_pose(
                    pose.rotation, pose.tvec, xintr, self.tip_offset_mm,
                    pose.tip_px, pose.marker_center_px)
        if self.require_stable and not pose.is_stable:
            return self._lose(
                f"位姿尚未稳定（样本 {pose.stability_samples}）",
                self._last_search_gray, pose=pose)

        # ---- input_scale 下 tip_px 需要还原到原始帧
        tip = self._filter_tip(
            (float(pose.tip_px[0]) * inv, float(pose.tip_px[1]) * inv),
            smooth=0.45 if pose.degraded else 1.0,
            allow_reset=not pose.degraded)
        axis = self._filter_axis(pose.axis_px)
        was_tracked = bool(markers) and all(
            getattr(m, "is_tracked", False) for m in markers)
        self._lost = 0
        self._empty_frames = 0
        self._last_tip = tip
        self._last_axis = axis
        self._last_pose = pose
        self._last_rms = float(pose.reproj_rms_px)
        self._last_edge = edge_px
        self._last_ids = list(pose.used_ids)
        self._last_ok_t = time.monotonic()
        self._last_intr = xintr
        try:
            self._last_origin_work = (float(pose.marker_center_px[0]),
                                      float(pose.marker_center_px[1]))
        except Exception:                             # noqa: BLE001
            self._last_origin_work = None
        self._last_track_box_work = (
            tuple(float(v) for v in self._track_box)
            if self._track_box is not None else None)
        state = "tracking" if was_tracked else "ok"
        return MarkerLocalization(
            ok=True, state=state, tip_px=tip, axis_px=axis, conf=float(conf),
            rms_px=float(pose.reproj_rms_px), edge_px=edge_px,
            ids=list(pose.used_ids), lost_frames=0, reason="",
            tracked=was_tracked, stable=bool(pose.is_stable),
            degraded=bool(pose.degraded),
            corner_window=bool(pose.used_corner_window),
            samples=int(pose.stability_samples),
            t_std_mm=float(pose.translation_std_mm),
            r_std_deg=float(pose.rotation_std_deg),
            tip_dwell_s=float(pose.tip_dwell_s),
            tip_stable=bool(pose.tip_stable),
            tip_dev_mm=float(pose.tip_dev_mm),
            ambiguous=bool(pose.orientation_ambiguous),
            branch_deg=float(pose.branch_angle_deg),
            pose=pose, info={"edge_px": edge_px,
                             "visible_ids": pose.visible_ids,
                             "rejected_ids": pose.rejected_ids,
                             "degraded": pose.degraded,
                             "used_previous_guess": pose.used_previous_guess})

    def _build_corner_observations(self, pose: MarkerPose,
                                   markers: list) -> list:
        """收集本帧参与求解的角点观测，供静止多帧联合优化使用。"""
        observations = []
        if self.pose_mode != "board":
            obj = _square_object_points(self.edge_mm)
            for mid, quad in pose.corners:
                if int(mid) != int(self.target_id):
                    continue
                for i in range(4):
                    observations.append(CornerObservation(
                        int(mid), tuple(float(v) for v in obj[i]),
                        (float(quad[i, 0]), float(quad[i, 1]))))
                break
            return observations
        board = self._board
        if board is None:
            return observations
        for mid, quad in pose.corners:
            definition = board.find(int(mid))
            if definition is None:
                continue
            for i in range(4):
                observations.append(CornerObservation(
                    int(mid),
                    tuple(float(v) for v in definition.corners_mm[i]),
                    (float(quad[i, 0]), float(quad[i, 1]))))
        return observations

    def _lose(self, reason: str, gray: np.ndarray | None = None,
              pose: MarkerPose | None = None) -> MarkerLocalization:
        self._lost += 1
        self._empty_frames += 1
        if self._stabilizer is not None:
            self._stabilizer.mark_miss()
        dwell = ((self._stabilizer.tip_dwell_s,
                  self._stabilizer.is_tip_stable,
                  self._stabilizer.tip_dev_mm)
                 if self._stabilizer is not None else (0.0, False, 0.0))
        diag = {}
        if gray is not None:
            # 画面诊断含 Laplacian，不能每帧全分辨率跑；节流 + 1/4 下采样。
            if (not self._diag_cache
                    or self._frame_idx - self._last_diag_idx >= 10):
                diag = _frame_diagnostics(gray)
                self._diag_cache = dict(diag)
                self._last_diag_idx = self._frame_idx
            else:
                diag = dict(self._diag_cache)
        full_reason = reason
        if diag.get("hint"):
            full_reason = f"{reason}；{diag['hint']}"
        now = time.monotonic()
        hold_ok = (self._last_tip is not None
                   and self._lost <= self.hold_frames
                   and (now - self._last_ok_t) <= self.hold_seconds)
        if hold_ok:
            decay = max(0.3, 1.0 - 0.06 * self._lost)
            tip_px = self._last_tip
            axis_px = self._last_axis
            predicted = False
            if self.pose_mode == "board" and self._last_intr is not None:
                pred = self._board_prediction(now)
                if pred is not None:
                    rvec_p, tvec_p, rot_p, _age = pred
                    try:
                        origin_px, tip_w, axis_p = self._project_pose_metrics(
                            rvec_p, tvec_p, rot_p, self._last_intr)
                        inv = 1.0 / max(1e-6, float(self.input_scale))
                        cand_tip = (float(tip_w[0]) * inv,
                                    float(tip_w[1]) * inv)
                        if (math.isfinite(cand_tip[0])
                                and math.isfinite(cand_tip[1])):
                            # 预测输出同样过尖端滤波器，和上一帧滤波状态衔接，
                            # 避免 normal↔predicted 切换时直接跳一截。
                            tip_px = self._filter_tip(
                                cand_tip, smooth=0.65, allow_reset=False)
                            axis_px = self._filter_axis(
                                (float(axis_p[0]), float(axis_p[1])))
                            predicted = True
                            base_box = self._last_track_box_work
                            base_org = self._last_origin_work
                            if base_box is not None and base_org is not None:
                                dx = float(origin_px[0] - base_org[0])
                                dy = float(origin_px[1] - base_org[1])
                                if abs(dx) <= 1600.0 and abs(dy) <= 1600.0:
                                    self._track_box = (
                                        base_box[0] + dx, base_box[1] + dy,
                                        base_box[2] + dx, base_box[3] + dy)
                    except Exception:                 # noqa: BLE001
                        pass
            return MarkerLocalization(
                ok=True, state="hold", tip_px=tip_px, axis_px=axis_px,
                conf=float(self._last_conf() * decay),
                rms_px=self._last_rms, edge_px=self._last_edge,
                ids=list(self._last_ids), lost_frames=self._lost,
                holding=True, predicted=bool(predicted),
                degraded=bool(getattr(self._last_pose, "degraded", False)),
                reason=full_reason, pose=pose, info=diag,
                tip_dwell_s=float(dwell[0]), tip_stable=bool(dwell[1]),
                tip_dev_mm=float(dwell[2]))
        state = "fallback" if self._lost >= self.fallback_after else "lost"
        self._track_box = None
        # 完全丢失后清掉平滑状态，重新捕获时不要把旧姿态混进来
        self._filt_p = None
        self._filt_v = None
        self._filt_n = 0
        self._filt_axis = None
        return MarkerLocalization(
            ok=False, state=state, tip_px=None, axis_px=None,
            rms_px=self._last_rms, edge_px=self._last_edge,
            ids=list(self._last_ids), lost_frames=self._lost,
            reason=full_reason, pose=pose, info=diag,
            tip_dwell_s=float(dwell[0]), tip_stable=bool(dwell[1]),
            tip_dev_mm=float(dwell[2]))

    def _last_conf(self) -> float:
        if self._last_pose is None:
            return 0.0
        return _confidence(self._last_pose, self.min_edge_px)

    def _detect(self, gray: np.ndarray, backend=None,
                min_edge_px: float | None = None) -> list:
        backend = backend or self._backend_for(
            gray, relaxed=False, min_edge_px=min_edge_px)
        try:
            corners, ids, _ = backend.detect(gray)
            self._last_error = ""
        except Exception as exc:                      # noqa: BLE001
            self._last_error = f"检测异常：{exc}"
            return []
        out = []
        if ids is None or len(ids) == 0:
            return out
        for quad, mid in zip(corners, np.asarray(ids).reshape(-1)):
            out.append(_marker_from_corners(int(mid), quad, False))
        return out

    def _min_edge_input(self) -> float:
        """检测输入图坐标系下的最小标记边长（与 min_edge_px 判定一致）。"""
        return max(4.0, float(self.min_edge_px)) * float(self.input_scale)

    def _backend_for(self, gray: np.ndarray, *, relaxed: bool = False,
                     min_edge_px: float | None = None):
        """按输入图最大边动态换算 minMarkerPerimeterRate 的检测器。

        OpenCV 的 minMarkerPerimeterRate 是相对**当前输入图**最大边；
        直接沿用全图参数去跑 480px ROI 时，0.01 只相当于约 4.8px 周长，
        大片噪声轮廓都会进入多边形筛选/解码，实测 480px ROI 单帧可到
        300~400ms。这里按“标记最小边长 × 4 × 0.75 容差”反推阈值，
        只保留有机会通过 min_edge_px 判定的候选。
        """
        if min_edge_px is None:
            return self._fallback if relaxed else self._backend
        max_dim = max(int(gray.shape[0]), int(gray.shape[1]), 1)
        # 候选轮廓预筛略宽于接受判定：按约 1.13×min_edge 估算最小打码边长
        # （min_edge=15 → 约 17px，方形码周长约 4×17=68px，阈值 3.4×15=51px，
        # 仍留 25% 余量），这样 15~16px 可解标记不会漏，同时把更小的噪声
        # 轮廓挡在解码之前，避免缩小 min_edge 后候选数暴涨拖慢检测。
        rate = min(1.0, max(0.01,
                            3.4 * float(min_edge_px) / float(max_dim)))
        key = (bool(relaxed), round(rate, 4))
        cache = getattr(self, "_backend_cache", None)
        if cache is None:
            cache = self._backend_cache = {}
        backend = cache.get(key)
        if backend is None:
            dictionary = self._backend.dictionary
            backend = _ArucoBackend(dictionary, relaxed=relaxed,
                                    min_perimeter_rate=rate)
            if len(cache) > 32:
                cache.clear()
            cache[key] = backend
        return backend

    def _required_ids(self) -> set:
        if self.pose_mode == "board" and self._board is not None:
            return {int(m.id) for m in self._board.markers}
        return {int(self.target_id)}

    def _needs_fallback(self, markers: list) -> bool:
        """当前结果是否缺少目标/Board 标记。

        Board 模式按 C# 参考实现：可见的 Board 标记不足最少数量（默认 2）时
        就算“缺”：只认出一个侧码时仍要继续跑放宽检测与局部放大重试，
        否则下一帧很容易因只剩 1 个码而丢失位姿。
        """
        if self.pose_mode == "board" and self._board is not None:
            known = {int(m.id) for m in markers
                     if self._board.find(int(m.id)) is not None}
            return len(known) < max(2, int(self.board_min_markers))
        if not markers:
            return True
        required = self._required_ids()
        return not any(int(m.id) in required for m in markers)

    @staticmethod
    def _merge(target: list, extra: list) -> None:
        index = {int(m.id): i for i, m in enumerate(target)}
        for marker in extra:
            i = index.get(int(marker.id))
            if i is None:
                index[int(marker.id)] = len(target)
                target.append(marker)
                continue
            old = target[i]
            if old.is_tracked and not marker.is_tracked:
                target[i] = marker
            elif (old.is_tracked == marker.is_tracked
                  and marker.edge_avg_px > old.edge_avg_px):
                target[i] = marker

    def _detect_with_fallback(self, gray: np.ndarray,
                              ox: int = 0, oy: int = 0,
                              allow_fallback: bool = True,
                              min_edge_px: float | None = None) -> list:
        markers = self._detect(gray, min_edge_px=min_edge_px)
        if (allow_fallback and self._needs_fallback(markers)
                and self._fallback is not None):
            # 从未见过标记时不必每次双路检测；每 6 个空帧做一次放宽搜索。
            if self._tracks or markers or self._empty_frames % 6 == 0:
                self._diag["fallback"] = True
                fallback = self._backend_for(
                    gray, relaxed=True, min_edge_px=min_edge_px)
                self._merge(markers, self._detect(gray, fallback))
        if ox or oy:
            off = np.array([ox, oy], np.float32)
            for m in markers:
                m.corners = m.corners + off
                m.center = (m.center[0] + ox, m.center[1] + oy)
        return markers

    def _hold_active(self, now: float | None = None) -> bool:
        """当前是否还处于短时保持/预测窗口内。"""
        if self._last_tip is None:
            return False
        now = time.monotonic() if now is None else float(now)
        return (self._lost < self.hold_frames
                and (now - self._last_ok_t) <= self.hold_seconds)

    def _heavy_retry_due(self, now: float) -> bool:
        """放宽检测/局部放大这类昂贵重试的节流门。"""
        if now - self._last_heavy_t < self.heavy_retry_s:
            return False
        self._last_heavy_t = now
        return True

    def _within_budget(self, t_start: float) -> bool:
        return ((time.perf_counter() - t_start) * 1000.0
                < self.frame_budget_ms)

    def _large_marker(self) -> bool:
        """已知标记足够大（>=50px）时，放宽检测/放大重试没有必要且很贵。"""
        return float(self._last_edge or 0.0) >= 50.0

    def _fallback_allowed(self, t_start: float) -> bool:
        """宽松检测仅在标记偏小且长时间未锁定（含首次搜索）时启用。"""
        if self._large_marker() or not self._within_budget(t_start):
            return False
        return (time.monotonic() - self._last_ok_t) >= 1.0

    # ------------------------------------------------ 分级调度：ROI / 全图
    @staticmethod
    def _gray(image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) \
            if image.ndim == 3 else image

    def _remember_gray(self, gray) -> None:
        if gray is not None:
            self._prev_gray = gray

    def _detect_near(self, bgr: np.ndarray) -> list:
        """ROI 跟踪 → 放宽检测 / 局部放大重试 → 全图搜索。

        对应 C# DetectRawMarkers：Board 模式虽然不做 LK 光流（追踪角点会在
        标记移开后滞留），但仍保留 ROI 放大重解；只认出 1 个 Board 码时不提前
        返回，继续补缺失的侧码。全图灰度按需生成，稳定锁定时零额外开销。
        """
        self._did_search = False
        self._last_search_gray = None
        t_start = time.perf_counter()
        now = time.monotonic()
        # 宽松检测/放大重试不每帧都跑：多个检测器叠在 2448x2048 上会
        # 把单帧推到 150ms 级，按 heavy_retry_s 节流后只偶尔补检。
        heavy = self._heavy_retry_due(now)
        gray_full = None

        def full_gray():
            nonlocal gray_full
            if gray_full is None:
                gray_full = self._gray(bgr)
            return gray_full

        roi_markers: list = []

        # 1) 上次位置附近
        if self._track_box is not None:
            x0, y0, x1, y1 = self._track_box
            size = min(max(self.roi_min_px, x1 - x0, y1 - y0),
                       self.roi_max_px)
            cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            half = size * 0.5 + self.roi_margin_px
            bx0 = max(0, int(round(cx - half)))
            by0 = max(0, int(round(cy - half)))
            bx1 = min(bgr.shape[1], int(round(cx + half)))
            by1 = min(bgr.shape[0], int(round(cy + half)))
            self._diag["box_px"] = int(max(bx1 - bx0, by1 - by0))
            if bx1 - bx0 >= 32 and by1 - by0 >= 32:
                gray = self._gray(bgr[by0:by1, bx0:bx1])
                self._did_search = True
                self._diag["roi"] = True
                self._last_search_gray = gray
                # ROI 内只跑主检测器：宽松检测留给全图搜索（长时间失锁时），
                # 避免每个 ROI 帧被放宽参数拖到 100ms 以上。
                markers = self._detect_with_fallback(
                    gray, bx0, by0, allow_fallback=False,
                    min_edge_px=self._min_edge_input())
                self._diag["det_ids"] = sorted(
                    int(m.id) for m in markers)
                # 局部放大重解：只补尚未检出的码（与 C# DetectTrackedRegions 一致）
                if (self._needs_fallback(markers) and self.zoom_retry
                        and self._tracks and heavy
                        and not self._large_marker()
                        and self._within_budget(t_start)):
                    self._diag["zoom"] = True
                    self._merge(markers, self._detect_zoom(
                        full_gray(), now,
                        exclude_ids={int(m.id) for m in markers}))
                if not self._needs_fallback(markers):
                    self._roi_miss = 0
                    self._update_track(markers)
                    self._remember_gray(gray_full)
                    return markers
                # 解码失败/不足时优先用光流（仅单标记模式启用，便宜）
                if self.optical_flow:
                    tracked = self._track_flow(full_gray(), now)
                    if tracked:
                        self._merge(markers, tracked)
                        if not self._needs_fallback(markers):
                            self._roi_miss = 0
                            self._update_track(markers)
                            self._remember_gray(gray_full)
                            return markers
                self._roi_miss += 1
                if markers:
                    # 部分命中：仍然刷新单码轨迹，但不让 track_box 缩水
                    self._update_track(markers)
                if (self._roi_miss < self.roi_miss_limit):
                    self._remember_gray(gray_full)
                    return markers
                # ROI 连续未命中后回到全图搜索（stride=1 时下一帧即可重捕）；
                # 不能因为 hold 预测仍有效就堵住全图搜索，否则快速平移时
                # ROI 框跟丢会把整个 hold 窗口都耗在错误的局部框里。
                self._track_box = None
                roi_markers = list(markers)
                # 不在同一帧继续叠全图搜索：留到下一帧错峰执行，
                # 避免 ROI+全图+zoom+fallback 叠成 300~600ms 的卡顿尖峰。
                self._remember_gray(gray_full)
                return roi_markers

        # 2) 全图搜索（按 stride 节流）
        if self._frame_idx - self._last_search_idx < self._search_stride():
            self._remember_gray(gray_full)
            return roi_markers
        self._last_search_idx = self._frame_idx
        self._did_search = True
        self._diag["full"] = True
        t_full = time.perf_counter()
        markers = self._detect_full(
            bgr,
            allow_fallback=(heavy and self._fallback_allowed(t_start)))
        self._diag["det_ids"] = sorted(int(m.id) for m in markers)
        self._diag["full_ms"] = round(
            (time.perf_counter() - t_full) * 1000.0, 1)
        if roi_markers:
            self._merge(markers, roi_markers)
        if self._needs_fallback(markers) and self.optical_flow:
            self._merge(markers, self._track_flow(full_gray(), now))
        if (self._needs_fallback(markers) and self.zoom_retry
                and self._tracks and heavy
                and not self._large_marker()
                and self._within_budget(t_start)):
            self._diag["zoom"] = True
            self._merge(markers, self._detect_zoom(
                full_gray(), now,
                exclude_ids={int(m.id) for m in markers}))
        if not self._needs_fallback(markers):
            self._roi_miss = 0
        if markers:
            self._update_track(markers)
        if gray_full is None and self.optical_flow and markers:
            # 首帧锁定后补一张全图灰度，下一帧光流才有同尺寸的上一帧
            gray_full = self._gray(bgr)
        self._remember_gray(gray_full if gray_full is not None
                            else self._last_search_gray)
        return markers

    def _search_stride(self) -> int:
        """刚丢失时快速找；长时间没看到就放慢，避免白烧全图检测。"""
        if self._lost < self.fast_search_frames:
            return self.search_stride
        return self.slow_search_stride

    def _should_search(self) -> bool:
        """本帧是否值得做灰度转换/检测（不改变 stride 计数）。"""
        if self._track_box is not None:
            return True
        return (self._frame_idx - self._last_search_idx
                >= self._search_stride())

    def _detect_full(self, bgr: np.ndarray,
                     allow_fallback: bool = True) -> list:
        """全图搜索：能降采样就降采样，再对每个候选做全分辨率精修。"""
        scale = float(np.clip(self.search_scale, 0.25, 1.0))
        if self.pose_mode == "board":
            # Board 小标记（12~15mm ≈ 25~40px）降采样会掉到 20px 以下：
            # 尺寸未知或偏小时全分辨率搜索；已知标记够大时 0.5 倍提速，
            # 再用 _refine 做全分辨率精修（漏检会在下方自动退回全分辨率）。
            edge = float(self._last_edge or 0.0)
            scale = 0.5 if edge > 0 and edge * 0.5 >= 28.0 else 1.0
        elif self._last_edge > 0:
            if self._last_edge * scale < 24.0:
                scale = 1.0
        else:
            # 首次锁定前不知道标记多大：降采样 / 全分辨率交替，
            # 保证小标记最多两次搜索也能锁上。
            if self._search_alt % 2 == 1:
                scale = 1.0
            self._search_alt += 1
        self._diag["scale"] = round(float(scale), 3)

        # 可选检测 ROI（原图像素 → 当前工作图坐标）
        image = bgr
        ox = oy = 0
        if self.search_roi is not None:
            s = self.input_scale
            rx, ry, rw, rh = (int(round(v * s)) for v in self.search_roi)
            rx = max(0, min(bgr.shape[1] - 1, rx))
            ry = max(0, min(bgr.shape[0] - 1, ry))
            rw = max(1, min(bgr.shape[1] - rx, rw))
            rh = max(1, min(bgr.shape[0] - ry, rh))
            image = bgr[ry:ry + rh, rx:rx + rw]
            ox, oy = rx, ry

        if scale < 0.999:
            small = cv2.resize(image, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
            gray = self._gray(small)
            self._last_search_gray = gray
            min_edge = self._min_edge_input()
            found = self._detect_with_fallback(
                gray, allow_fallback=allow_fallback,
                min_edge_px=min_edge * scale)
            inv = 1.0 / scale
            markers = []
            for m in found:
                quad = m.corners * inv + np.array([ox, oy], np.float32)
                markers.append(_marker_from_corners(m.id, quad, m.is_tracked))
            if not markers and self._last_edge > 0:
                # 上次尺寸偏大但这次降采样漏检（例如板子拿远了）：
                # 立刻按全分辨率再搜一次兜底，避免一直卡在 0.5 倍。
                scale = 1.0
                self._diag["scale"] = 1.0
                gray = self._gray(image)
                self._last_search_gray = gray
                markers = self._detect_with_fallback(
                    gray, ox, oy, allow_fallback=allow_fallback,
                    min_edge_px=min_edge)
        else:
            gray = self._gray(image)
            self._last_search_gray = gray
            markers = self._detect_with_fallback(
                gray, ox, oy, allow_fallback=allow_fallback,
                min_edge_px=self._min_edge_input())
        if self.refine and scale < 0.999:
            t_ref = time.perf_counter()
            markers = [self._refine(bgr, m) for m in markers]
            self._diag["refine_ms"] = round(
                (time.perf_counter() - t_ref) * 1000.0, 1)
            self._diag["refine_n"] = len(markers)
        return markers

    def _detect_in(self, crop: np.ndarray, ox: int, oy: int,
                   min_edge_px: float | None = None) -> list:
        """在裁剪图上检测并把角点偏移回全图（精修只跑主检测器）。"""
        return self._detect_with_fallback(
            crop, ox, oy, allow_fallback=False, min_edge_px=min_edge_px)

    def _refine(self, bgr: np.ndarray, marker: DetectedMarker) -> DetectedMarker:
        """在降采样粗定位的全分辨率小 ROI 里重检，拿回亚像素角点。"""
        quad = marker.corners
        pad = float(np.clip(marker.edge_avg_px * 0.45, 12.0, 80.0))
        x0 = max(0, int(np.floor(quad[:, 0].min() - pad)))
        y0 = max(0, int(np.floor(quad[:, 1].min() - pad)))
        x1 = min(bgr.shape[1], int(np.ceil(quad[:, 0].max() + pad)))
        y1 = min(bgr.shape[0], int(np.ceil(quad[:, 1].max() + pad)))
        if x1 - x0 < 24 or y1 - y0 < 24:
            return marker
        crop = bgr[y0:y1, x0:x1]
        found = self._detect_in(self._gray(crop), x0, y0,
                                min_edge_px=self._min_edge_input())
        same = [m for m in found if int(m.id) == int(marker.id)]
        if not same:
            return marker
        return max(same, key=lambda m: m.edge_avg_px)

    # ------------------------------------------------ 光流 / 局部放大
    def _track_flow(self, gray: np.ndarray, now: float) -> list:
        """解码失败时用金字塔 LK 跟住 4 个角点（前向-后向校验）。"""
        if (self._prev_gray is None
                or self._prev_gray.shape != gray.shape
                or not self._tracks):
            return []
        required = self._required_ids()
        cands = [(mid, t) for mid, t in self._tracks.items()
                 if int(mid) in required
                 and now - float(t["last_seen"]) <= 2.0
                 and now - float(t["last_detected"]) <= 2.0
                 and int(t["tracked_frames"]) < 60]
        cands.sort(key=lambda kv: -float(kv[1]["last_seen"]))
        cands = cands[:4] if self.pose_mode == "board" else cands[:1]
        if not cands:
            return []
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
                    30, 0.01)
        out = []
        for mid, track in cands:
            prev_corners = np.asarray(track["corners"], np.float32).reshape(4, 2)
            pts = prev_corners.reshape(-1, 1, 2)
            try:
                nxt, status, err = cv2.calcOpticalFlowPyrLK(
                    self._prev_gray, gray, pts, None,
                    winSize=(15, 15), maxLevel=3, criteria=criteria)
                back, back_status, _ = cv2.calcOpticalFlowPyrLK(
                    gray, self._prev_gray, nxt, None,
                    winSize=(15, 15), maxLevel=3, criteria=criteria)
            except cv2.error:
                continue
            if nxt is None or status is None or back is None \
                    or back_status is None:
                continue
            nxt = np.asarray(nxt, np.float32).reshape(4, 2)
            back = np.asarray(back, np.float32).reshape(4, 2)
            status = np.asarray(status).reshape(-1)
            back_status = np.asarray(back_status).reshape(-1)
            if len(status) < 4 or len(back_status) < 4:
                continue
            errs = None if err is None else np.asarray(err).reshape(-1)
            ok = True
            for i in range(4):
                if status[i] == 0 or not np.isfinite(nxt[i]).all():
                    ok = False
                    break
                if errs is not None and len(errs) > i and float(errs[i]) > 200:
                    ok = False
                    break
            if not ok:
                continue
            back_err = max(float(np.linalg.norm(back[i] - prev_corners[i]))
                           for i in range(4))
            if back_status.min() == 0 or back_err > 1.5:
                continue
            disp = max(float(np.linalg.norm(nxt[i] - prev_corners[i]))
                       for i in range(4))
            if disp > max(35.0, float(track["edge"]) * 0.8):
                continue
            marker = _marker_from_corners(int(mid), nxt, True)
            ratio = marker.edge_avg_px / max(1.0, float(track["edge"]))
            if ratio < 0.5 or ratio > 2.0 or marker.edge_min_px < 6:
                continue
            if not _has_dark_border(gray, marker.corners):
                continue
            out.append(marker)
        return out

    def _detect_zoom(self, gray: np.ndarray, now: float,
                     exclude_ids=None) -> list:
        """在上一帧标记位置附近裁剪并放大后重试解码（小标记/轻微模糊）。"""
        required = self._required_ids()
        exclude = {int(v) for v in (exclude_ids or ())}
        cands = [(mid, t) for mid, t in self._tracks.items()
                 if int(mid) in required and int(mid) not in exclude
                 and now - float(t["last_seen"]) <= 0.8]
        cands.sort(key=lambda kv: -float(kv[1]["last_seen"]))
        # 每次最多放大重试 1 个候选：多候选叠着跑每次数倍耗时
        cands = cands[:1]
        out = []
        for mid, track in cands:
            corners = np.asarray(track["corners"], np.float32).reshape(4, 2)
            x0 = int(np.floor(corners[:, 0].min()))
            y0 = int(np.floor(corners[:, 1].min()))
            w = max(1, int(np.ceil(corners[:, 0].max())) - x0)
            h = max(1, int(np.ceil(corners[:, 1].max())) - y0)
            pad = max(30, int(round(max(w, h) * 0.9)))
            x = max(0, x0 - pad)
            y = max(0, y0 - pad)
            ww = min(gray.shape[1] - x, w + pad * 2)
            hh = min(gray.shape[0] - y, h + pad * 2)
            if ww < 24 or hh < 24:
                continue
            crop = gray[y:y + hh, x:x + ww]
            edge = float(track["edge"])
            scale = 2.5 if edge < 60 else 2.0 if edge < 100 else \
                1.5 if edge < 180 else 1.0
            scale = min(scale, 1000.0 / max(ww, hh))
            if scale < 1.2:
                scale = 1.0
            if scale > 1.0:
                inp = cv2.resize(crop, None, fx=scale, fy=scale,
                                 interpolation=cv2.INTER_CUBIC)
            else:
                inp = crop
            found = self._detect(inp, min_edge_px=self._min_edge_input())
            if not found and self._fallback is not None:
                found = self._detect(
                    inp, self._backend_for(
                        inp, relaxed=True, min_edge_px=self._min_edge_input()))
            for m in found:
                if int(m.id) != int(mid):
                    continue
                quad = m.corners / scale + np.array([x, y], np.float32)
                marker = _marker_from_corners(int(mid), quad, False)
                ratio = marker.edge_avg_px / max(1.0, edge)
                if ratio < 0.5 or ratio > 2.0:
                    continue
                out.append(marker)
                break
        return out

    # ------------------------------------------------ 跟踪状态
    def _update_track(self, markers: list) -> None:
        now = time.monotonic()
        used = self._used_markers(markers)
        for m in markers:
            mid = int(m.id)
            track = self._tracks.get(mid)
            if track is None:
                self._tracks[mid] = {
                    "corners": m.corners.copy(), "edge": float(m.edge_avg_px),
                    "last_seen": now, "last_detected": now,
                    "tracked_frames": 0}
            else:
                track["corners"] = m.corners.copy()
                track["edge"] = float(m.edge_avg_px)
                track["last_seen"] = now
                if getattr(m, "is_tracked", False):
                    track["tracked_frames"] = int(track["tracked_frames"]) + 1
                else:
                    track["last_detected"] = now
                    track["tracked_frames"] = 0
        if used:
            xs = np.concatenate([m.corners[:, 0] for m in used])
            ys = np.concatenate([m.corners[:, 1] for m in used])
            cur = (float(xs.min()), float(ys.min()),
                   float(xs.max()), float(ys.max()))
            complete = True
            if self.pose_mode == "board" and self._board is not None:
                known = {int(m.id) for m in used}
                complete = len(known) >= max(2, int(self.board_min_markers))
            if complete or self._track_box is None:
                self._track_box = cur
            else:
                # Board 只认出一部分码：保持上一完整框，并与最近轨迹取并集，
                # 防止下一帧 ROI 缩到单个码周围把其它斜面码裁掉。
                boxes = [self._track_box, cur]
                required = self._required_ids()
                for mid, tr in self._tracks.items():
                    if int(mid) not in required:
                        continue
                    if now - float(tr["last_seen"]) > 0.8:
                        continue
                    c = np.asarray(tr["corners"], np.float32).reshape(4, 2)
                    boxes.append((float(c[:, 0].min()),
                                  float(c[:, 1].min()),
                                  float(c[:, 0].max()),
                                  float(c[:, 1].max())))
                self._track_box = (
                    min(b[0] for b in boxes), min(b[1] for b in boxes),
                    max(b[2] for b in boxes), max(b[3] for b in boxes))
        stale = [mid for mid, t in self._tracks.items()
                 if now - float(t["last_seen"]) > 0.8]
        for mid in stale:
            self._tracks.pop(mid, None)
        if len(self._tracks) > 8:
            keep = sorted(self._tracks.items(),
                          key=lambda kv: -float(kv[1]["last_seen"]))[:8]
            self._tracks = dict(keep)

    def _used_markers(self, markers: list) -> list:
        if self.pose_mode == "board" and self._board is not None:
            return [m for m in markers if self._board.find(int(m.id)) is not None]
        return [m for m in markers if int(m.id) == self.target_id]

    def _filter_tip(self, tip, *, smooth: float = 1.0,
                    allow_reset: bool = True):
        """尖端 alpha-β 滤波：自适应增益抑制手抖，同时快速跟上真实运动。

        alpha/beta 越大越跟手、越小越稳。残差小（<4px）按噪声压低增益，
        残差大（>~32px）按真实运动提高增益；降级/预测帧可用 smooth<1 与
        allow_reset=False 限制单帧修正幅度，避免单码/预测切换时尖端跳变。
        """
        z = np.asarray(tip, np.float64).reshape(2)
        if self.tip_filter_alpha >= 0.999:
            return (float(z[0]), float(z[1]))
        if self._filt_p is None:
            self._filt_p = z.copy()
            self._filt_v = np.zeros(2, np.float64)
            self._filt_n = 1
            return (float(z[0]), float(z[1]))
        if self._filt_n == 1:
            self._filt_v = z - self._filt_p
            self._filt_p = z.copy()
            self._filt_n = 2
            return (float(z[0]), float(z[1]))
        pred = self._filt_p + self._filt_v
        res = z - pred
        r = float(np.linalg.norm(res))
        if r > self.tip_jump_reset_px:
            if allow_reset and smooth >= 0.99:
                # 重捕获/瞬移：直接接受测量，别让旧速度拖尾
                self._filt_p = z.copy()
                self._filt_v = np.zeros(2, np.float64)
                return (float(z[0]), float(z[1]))
            # 降级/预测帧不做硬重置：限幅后慢慢靠拢，避免单帧大跳
            res = res * (self.tip_jump_reset_px / max(r, 1e-9)) * 0.5
            r = float(np.linalg.norm(res))
        # 残差 4px 以下按噪声强平滑，32px 以上按真实运动快速跟随
        adapt = min(1.0, max(0.0, (r - 4.0) / 28.0))
        scale = max(0.05, float(smooth))
        alpha = float(self.tip_filter_alpha) * scale * (0.55 + 0.75 * adapt)
        beta = float(self.tip_filter_beta) * scale * (0.45 + 1.2 * adapt)
        alpha = min(0.95, max(0.02, alpha))
        beta = min(0.5, max(0.005, beta))
        self._filt_p = pred + alpha * res
        self._filt_v = self._filt_v + beta * res
        return (float(self._filt_p[0]), float(self._filt_p[1]))

    def _filter_axis(self, axis):
        """轴向只做轻量低通（轴向没有杠杆放大，不需要强滤波）。"""
        if axis is None:
            return None
        a = np.asarray(axis, np.float64).reshape(2)
        if not self.axis_filter:
            return (float(a[0]), float(a[1]))
        if self._filt_axis is None:
            self._filt_axis = a.copy()
        else:
            self._filt_axis = 0.5 * a + 0.5 * self._filt_axis
            n = float(np.linalg.norm(self._filt_axis))
            if n > 1e-9:
                self._filt_axis = self._filt_axis / n
        return (float(self._filt_axis[0]), float(self._filt_axis[1]))

    # ------------------------------------------------------------ 单标记
    def _pose_single(self, markers: list, intr: Intrinsics,
                     now: float | None = None) -> MarkerPose | None:
        targets = [m for m in markers if int(m.id) == self.target_id]
        # 家族 ID 可能重复出现在 Board 场景；单标记取面积最大者
        target = max(targets, key=lambda m: m.edge_avg_px) if targets else None
        if target is None:
            seen = sorted({int(m.id) for m in markers})
            self._last_reason_extra = (
                f"检测到其它 ID {seen}，目标 ID 是 {self.target_id}")
            return None
        obj = _square_object_points(self.edge_mm)
        img = target.corners.astype(np.float64)
        no_guess = _solve_candidate(obj, img, intr)
        if no_guess is None:
            return None
        chosen = no_guess
        ambiguous = False
        branch = 0.0
        used_guess = False
        # 位姿连续性：以上一帧为初值，延续同一镜像分支，避免底边中心突然翻转
        if self._can_use_previous(target):
            guess = _solve_candidate(obj, img, intr,
                                     (self._last_rvec, self._last_tvec))
            if guess is not None:
                branch = _rot_angle_deg(guess[2], no_guess[2])
                ambiguous = (branch > 20.0 and no_guess[3] <= 2.0
                             and guess[3] <= 2.0)
                if guess[3] <= max(1.5, no_guess[3] + 2.0):
                    chosen = guess
                    used_guess = True
        rvec, tvec, rot, rms = chosen
        local_tip = np.array([0.0, 0.0, -self.tip_offset_mm], np.float64)
        tip_cam = rot @ local_tip + tvec.reshape(3)
        r0 = np.zeros((3, 1), np.float64)
        t0 = np.zeros((3, 1), np.float64)
        pts, _ = cv2.projectPoints(
            np.asarray([tvec.reshape(3), tip_cam], np.float32).reshape(-1, 1, 3),
            r0, t0, intr.matrix(), intr.dist())
        pts = pts.reshape(-1, 2)
        center_px = tuple(float(v) for v in pts[0])
        tip_px = tuple(float(v) for v in pts[1])
        axis = _axis_from_pose(rot, tvec, intr, self.tip_offset_mm,
                               tip_px, center_px)
        valid = bool(np.isfinite(tvec).all() and tvec[2] > 0
                     and np.isfinite(pts).all())
        self._last_rvec = np.asarray(rvec, np.float64).reshape(3, 1).copy()
        self._last_tvec = np.asarray(tvec, np.float64).reshape(3, 1).copy()
        self._last_corners = target.corners.copy()
        self._last_pose_t = time.monotonic()
        self._last_edge_mm = self.edge_mm
        return MarkerPose(
            rvec=rvec, tvec=tvec.reshape(3), rotation=rot,
            reproj_rms_px=float(rms), tip_camera_mm=tip_cam,
            tip_px=tip_px, marker_center_px=center_px, axis_px=axis,
            corners=[(int(target.id), target.corners.copy())],
            geometry_valid=valid, used_ids=[int(target.id)],
            visible_ids=[int(target.id)], edge_px=float(target.edge_avg_px),
            orientation_ambiguous=bool(ambiguous),
            branch_angle_deg=float(branch),
            used_previous_guess=bool(used_guess))

    def _can_use_previous(self, target: DetectedMarker) -> bool:
        if not self.pose_continuity:
            return False
        if (self._last_rvec is None or self._last_tvec is None
                or self._last_corners is None):
            return False
        if time.monotonic() - self._last_pose_t > self.continuity_max_age_s:
            return False
        if abs(self._last_edge_mm - self.edge_mm) > 1e-6:
            return False
        try:
            disp = float(np.max(np.linalg.norm(
                np.asarray(target.corners, np.float64)
                - np.asarray(self._last_corners, np.float64), axis=1)))
        except ValueError:
            return False
        return disp <= max(12.0, target.edge_avg_px * 0.25)

    # ------------------------------------------------------------ 环绕 Board
    def _reset_board_continuity(self) -> None:
        self._board_last_rvec = None
        self._board_last_tvec = None
        self._board_last_rotation = None
        self._board_last_t = -1e9
        self._board_vel_t = np.zeros(3, np.float64)
        self._board_vel_w = np.zeros(3, np.float64)
        self._board_pending_rvec = None
        self._board_pending_tvec = None
        self._board_pending_rotation = None
        self._board_pending_t = -1e9
        self._board_pending_count = 0
        self._last_intr = None
        self._last_origin_work = None
        self._last_track_box_work = None

    def _pose_board(self, markers: list, intr: Intrinsics,
                    enable_continuity: bool = True) -> MarkerPose | None:
        board = self._board
        if board is None:
            return None
        visible = {}
        unknown = []
        for m in markers:
            if board.find(int(m.id)) is None:
                unknown.append(int(m.id))
                continue
            prev = visible.get(int(m.id))
            if prev is None or m.edge_avg_px > prev.edge_avg_px:
                visible[int(m.id)] = m
        if not visible:
            self._last_reason_extra = (
                f"检测到 ID {sorted({int(m.id) for m in markers})}，"
                "但不在 Board 配置中")
            return None

        # 参与联合解的标记选择（与 C# 版一致）：
        # 优先本帧重新解码的侧码（>=2），避开顶码 φ/中心误差对偏航的拉扯；
        # 其次任意解码标记；再退到侧码（含跟踪）；最后才用全部可见标记。
        decoded = [m for m in visible.values() if not m.is_tracked]
        decoded_sides = [m for m in decoded
                         if not _is_top_facing_marker(m, board)]
        sides = [m for m in visible.values()
                 if not _is_top_facing_marker(m, board)]
        if len(decoded_sides) >= 2:
            pool = decoded_sides
        elif len(decoded) >= 2:
            pool = decoded
        elif len(sides) >= 2:
            pool = sides
        else:
            pool = list(visible.values())
        used = sorted(pool, key=lambda m: int(m.id))
        rejected: list = []
        if len(used) < self.board_min_markers:
            if len(used) == 1:
                single = self._pose_board_single(
                    used[0], board, intr, visible, unknown, list(rejected))
                if single is not None:
                    return single
            self._last_reason_extra = (
                f"Board 位姿至少需要 {self.board_min_markers} 个标记；"
                f"当前只看到 {len(used)} 个")
            return None

        # 整码粗剔除 → SolveRobust 内部再做逐角点鲁棒
        solution = None
        for _ in range(2):
            solution = self._solve_board_robust(
                used, board, intr, enable_continuity)
            if solution is None:
                break
            residuals = _board_residuals(used, board, intr,
                                         solution.rvec, solution.tvec)
            worst = max(residuals, key=lambda r: r["rms_px"]) \
                if residuals else None
            if worst is None or worst["rms_px"] <= 8.0 or len(used) <= 2:
                break
            drop = next((d for d in used if int(d.id) == int(worst["id"])),
                        None)
            if drop is None:
                break
            used.remove(drop)
            rejected.append(int(drop.id))
        if solution is None or not used:
            return None
        rvec, tvec, rot, rms = (solution.rvec, solution.tvec,
                                solution.rotation, solution.rms)
        if not _normals_face_camera(used, board, rot, tvec.reshape(3)):
            self._last_reason_extra = (
                "位姿法线方向与标记朝向不一致（可能是单标记镜像解），"
                "本帧不输出位姿")
            return None

        residue = _board_residuals(visible.values(), board, intr,
                                   rvec, tvec)
        used_ids = {int(d.id) for d in used}
        for r in residue:
            r["used"] = int(r["id"]) in used_ids

        if not self._accept_board_continuity(rvec, tvec, rot,
                                             enable_continuity):
            return None

        origin_cam = tvec.reshape(3)
        local_tip = np.array([0.0, 0.0, -self.tip_offset_mm], np.float64)
        tip_cam = rot @ local_tip + origin_cam
        axis_end = rot @ np.array([0.0, 0.0, -50.0], np.float64) + tip_cam
        r0 = np.zeros((3, 1), np.float64)
        t0 = np.zeros((3, 1), np.float64)
        pts, _ = cv2.projectPoints(
            np.asarray([origin_cam, tip_cam, axis_end],
                       np.float32).reshape(-1, 1, 3),
            r0, t0, intr.matrix(), intr.dist())
        pts = pts.reshape(-1, 2)
        origin_px = tuple(float(v) for v in pts[0])
        tip_px = tuple(float(v) for v in pts[1])
        axis = _unit(pts[2] - pts[1])
        valid = bool(np.isfinite(tvec).all() and origin_cam[2] > 0
                     and np.isfinite(pts).all())
        edge = float(min(m.edge_avg_px for m in used)) if used else 0.0
        return MarkerPose(
            rvec=rvec, tvec=tvec.reshape(3), rotation=rot,
            reproj_rms_px=float(rms), tip_camera_mm=tip_cam,
            tip_px=tip_px, marker_center_px=origin_px, axis_px=axis,
            corners=[(int(d.id), d.corners.copy()) for d in used],
            geometry_valid=valid, used_ids=sorted(used_ids),
            visible_ids=sorted(visible), unknown_ids=sorted(set(unknown)),
            rejected_ids=sorted(rejected), residuals=residue,
            degraded=bool(len(used) == 1), edge_px=edge)

    def _pose_board_single(self, marker: DetectedMarker, board: ToolBoard,
                           intr: Intrinsics, visible: dict, unknown: list,
                           rejected: list) -> MarkerPose | None:
        """仅 1 个 Board 码可见时的降级位姿：用上一帧/预测位姿选分支。

        翻转/晃动时常见只剩顶码（ID 0）或单个侧码可见；平面单码 PnP 有
        镜像二义性，这里同时取 IPPE 两个解 + 上一帧初值迭代解，选最贴近
        预测轨迹且重投影/法线都合格的一支，标记 degraded 供上层决定是否
        计入工步完成。
        """
        now = time.monotonic()
        prev_R = prev_t = None
        pred = self._board_prediction(now)
        if pred is not None:
            _rvec_p, tvec_p, R_p, _age = pred
            prev_R = np.asarray(R_p, np.float64)
            prev_t = np.asarray(tvec_p, np.float64).reshape(3)
        elif self._can_use_board_previous(now):
            prev_R = np.asarray(self._board_last_rotation, np.float64)
            prev_t = np.asarray(self._board_last_tvec,
                                np.float64).reshape(3)
        if prev_R is None or prev_t is None:
            return None
        definition = board.find(int(marker.id))
        if definition is None:
            return None
        obj = np.asarray(definition.corners_mm, np.float32).reshape(-1, 3)
        img = np.asarray(marker.corners, np.float64).reshape(-1, 2)
        candidates = []
        try:
            _n, rvecs, tvecs, _reproj = cv2.solvePnPGeneric(
                obj, img, intr.matrix(), intr.dist(), None, None, False,
                cv2.SOLVEPNP_IPPE)
            for rv, tv in zip(rvecs or [], tvecs or []):
                candidates.append((np.asarray(rv, np.float64).reshape(3, 1),
                                   np.asarray(tv, np.float64).reshape(3)))
        except Exception:                             # noqa: BLE001
            pass
        try:
            rv0 = cv2.Rodrigues(prev_R)[0].reshape(3, 1)
            tv0 = prev_t.reshape(3, 1).copy()
            ok, rv, tv = cv2.solvePnP(
                obj, img, intr.matrix(), intr.dist(), rv0, tv0, True,
                cv2.SOLVEPNP_ITERATIVE)
            if ok:
                candidates.append((np.asarray(rv, np.float64).reshape(3, 1),
                                   np.asarray(tv, np.float64).reshape(3)))
        except Exception:                             # noqa: BLE001
            pass
        dt_last = min(0.25, max(0.0, now - float(self._board_last_t)))
        tol_t = max(80.0, 35.0 + 1200.0 * dt_last)
        tol_r = max(28.0, 12.0 + 240.0 * dt_last)
        rms_limit = max(2.0, min(float(self.max_reproj_px), 3.0))
        best = None
        for rvec, tvec in candidates:
            if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
                continue
            if float(tvec[2]) <= 1e-3:
                continue
            try:
                rotation = cv2.Rodrigues(rvec)[0]
            except cv2.error:
                continue
            if not _normals_face_camera([marker], board, rotation, tvec):
                continue
            rms = _reproj_rms(obj, img, rvec, tvec, intr)
            if rms > rms_limit:
                continue
            err_t = float(np.linalg.norm(tvec - prev_t))
            err_r = _axis_tilt_deg(rotation, prev_R)
            if err_t > tol_t or err_r > tol_r:
                continue
            score = err_t / 50.0 + err_r / 15.0 + rms
            if best is None or score < best[0]:
                best = (score, rvec, tvec, rotation, rms)
        if best is None:
            return None
        _score, rvec, tvec, rotation, rms = best
        # 像素空间再校验：单码深度/倾角噪声较大，若投影尖端相对预测轨迹
        # 偏离过大（常见 100~200px 跳变），宁可让预测帧桥接也不要输出跳点。
        try:
            rv_prev = cv2.Rodrigues(prev_R)[0]
            _op, tip_prev, _ap = self._project_pose_metrics(
                rv_prev, prev_t, prev_R, intr)
            _oc, tip_cur, _ac = self._project_pose_metrics(
                rvec, tvec, rotation, intr)
            jump_px = float(np.linalg.norm(
                np.asarray(tip_cur) - np.asarray(tip_prev)))
            tol_px = max(55.0, 25.0 + 700.0 * dt_last)
            if jump_px > tol_px:
                self._last_reason_extra = (
                    f"单码位姿偏离预测 {jump_px:.0f}px > {tol_px:.0f}px，已拒绝")
                return None
        except Exception:                             # noqa: BLE001
            pass
        # 单码候选已经在上面按预测位姿/法线/重投影筛过分支，不再套二次
        # 待确认门控（否则单码重建期每帧都进 pending 反而连不上）；
        # 速度用低权重更新，避免单码深度噪声带抖主状态。
        self._remember_board_pose(rvec, tvec, rotation, now=now,
                                  vel_weight=0.25)
        origin_cam = np.asarray(tvec, np.float64).reshape(3)
        local_tip = np.array([0.0, 0.0, -self.tip_offset_mm], np.float64)
        tip_cam = rotation @ local_tip + origin_cam
        axis_end = (rotation @ np.array([0.0, 0.0, -50.0], np.float64)
                    + tip_cam)
        r0 = np.zeros((3, 1), np.float64)
        t0 = np.zeros((3, 1), np.float64)
        pts, _ = cv2.projectPoints(
            np.asarray([origin_cam, tip_cam, axis_end], np.float32)
            .reshape(-1, 1, 3), r0, t0, intr.matrix(), intr.dist())
        pts = pts.reshape(-1, 2)
        origin_px = tuple(float(v) for v in pts[0])
        tip_px = tuple(float(v) for v in pts[1])
        axis = _unit(pts[2] - pts[1])
        valid = bool(np.isfinite(tvec).all() and origin_cam[2] > 0
                     and np.isfinite(pts).all())
        return MarkerPose(
            rvec=np.asarray(rvec, np.float64).reshape(3, 1),
            tvec=origin_cam, rotation=rotation,
            reproj_rms_px=float(rms), tip_camera_mm=tip_cam,
            tip_px=tip_px, marker_center_px=origin_px, axis_px=axis,
            corners=[(int(marker.id), marker.corners.copy())],
            geometry_valid=valid, used_ids=[int(marker.id)],
            visible_ids=sorted(visible), unknown_ids=sorted(set(unknown)),
            rejected_ids=sorted(rejected),
            residuals=[{"id": int(marker.id), "rms_px": float(rms),
                        "used": True}],
            degraded=True, edge_px=float(marker.edge_avg_px))

    # ------------------------------------------------ Board 求解/连续性
    def _solve_board_robust(self, markers: list, board: ToolBoard,
                            intr: Intrinsics, enable_continuity: bool):
        observations = self._board_observations(markers, board)
        if len(observations) < 6:
            return None
        sqpnp = getattr(cv2, "SOLVEPNP_SQPNP", None)
        solve = None
        if sqpnp is not None:
            solve = self._solve_board_obs(observations, intr, None, sqpnp)
        if solve is None:
            solve = self._solve_board_obs(observations, intr, None,
                                          cv2.SOLVEPNP_ITERATIVE)
        if solve is None:
            return None
        refined = self._solve_board_obs(
            observations, intr, (solve.rvec, solve.tvec),
            cv2.SOLVEPNP_ITERATIVE)
        if refined is not None and refined.rms <= solve.rms + 0.5:
            solve = refined

        if enable_continuity and self._can_use_board_previous():
            previous = self._solve_board_obs(
                observations, intr,
                (self._board_last_rvec, self._board_last_tvec),
                cv2.SOLVEPNP_ITERATIVE)
            if (previous is not None
                    and previous.rms <= max(1.2, solve.rms + 0.5)
                    and self._board_close_to_previous(previous)):
                solve = previous

        # 逐角点鲁棒：单角点/单码部分角点被反光或边缘跳动带偏时，
        # 不让它主导整帧（最多 2 轮）。
        for _ in range(2):
            residuals = solve.residuals
            threshold = _corner_residual_threshold(residuals)
            inliers = [o for o, r in zip(observations, residuals)
                       if r <= threshold]
            if len(inliers) == len(observations) or len(inliers) < 6:
                break
            robust = None
            if sqpnp is not None:
                robust = self._solve_board_obs(inliers, intr, None, sqpnp)
            if robust is None:
                robust = self._solve_board_obs(
                    inliers, intr, (solve.rvec, solve.tvec),
                    cv2.SOLVEPNP_ITERATIVE)
            if robust is None:
                break
            refined = self._solve_board_obs(
                inliers, intr, (robust.rvec, robust.tvec),
                cv2.SOLVEPNP_ITERATIVE)
            if refined is not None and refined.rms <= robust.rms + 0.5:
                robust = refined
            observations = inliers
            solve = robust
        return solve

    def _board_observations(self, markers: list, board: ToolBoard) -> list:
        observations = []
        for marker in markers:
            definition = board.find(int(marker.id))
            if definition is None:
                continue
            for i in range(4):
                observations.append(CornerObservation(
                    int(marker.id),
                    tuple(float(v) for v in definition.corners_mm[i]),
                    (float(marker.corners[i, 0]),
                     float(marker.corners[i, 1]))))
        return observations

    def _solve_board_obs(self, observations: list, intr: Intrinsics,
                         init, method):
        obj = np.asarray([o.object_point for o in observations], np.float32)
        img = np.asarray([o.image_point for o in observations], np.float64)
        rvec = np.zeros((3, 1), np.float64)
        tvec = np.zeros((3, 1), np.float64)
        use_guess = init is not None
        if init is not None:
            rvec = np.asarray(init[0], np.float64).reshape(3, 1).copy()
            tvec = np.asarray(init[1], np.float64).reshape(3, 1).copy()
        try:
            ok, rvec, tvec = cv2.solvePnP(
                obj, img, intr.matrix(), intr.dist(),
                rvec, tvec, use_guess, method)
        except cv2.error:
            return None
        if not ok:
            return None
        rvec = np.asarray(rvec, np.float64).reshape(3, 1)
        tvec = np.asarray(tvec, np.float64).reshape(3, 1)
        if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
            return None
        if float(tvec[2, 0]) <= 0:
            return None
        rotation = cv2.Rodrigues(rvec)[0]
        projected, _ = cv2.projectPoints(
            obj, rvec, tvec, intr.matrix(), intr.dist())
        projected = projected.reshape(-1, 2)
        residuals = np.linalg.norm(projected - img, axis=1)
        rms = float(np.sqrt(np.mean(residuals ** 2)))
        return _BoardSolve(rvec=rvec, tvec=np.asarray(tvec).reshape(3),
                           rotation=rotation, rms=rms,
                           residuals=residuals.tolist())

    def _can_use_board_previous(self, now: float | None = None) -> bool:
        if (self._board_last_rvec is None
                or self._board_last_tvec is None
                or self._board_last_rotation is None):
            return False
        now = time.monotonic() if now is None else float(now)
        return now - self._board_last_t <= self.continuity_max_age_s

    def _board_close_to_previous(self, solve) -> bool:
        dt = float(np.linalg.norm(solve.tvec.reshape(3)
                                  - np.asarray(self._board_last_tvec).reshape(3)))
        dr = _axis_tilt_deg(solve.rotation, self._board_last_rotation)
        return dt <= 8.0 and dr <= 5.0

    @staticmethod
    def _predict_board_pose_from(tvec, rotation, vel_t, vel_w, dt):
        """按常速度外推板位姿（mm / rad，相机系）。"""
        dt = max(0.0, float(dt))
        tv = np.asarray(tvec, np.float64).reshape(3).copy()
        tv = tv + np.asarray(vel_t, np.float64).reshape(3) * dt
        w = np.asarray(vel_w, np.float64).reshape(3) * dt
        R = np.asarray(rotation, np.float64).copy()
        ang = float(np.linalg.norm(w))
        if ang > 1e-9:
            try:
                dR = cv2.Rodrigues(w.reshape(3, 1))[0]
                R = dR @ R
            except cv2.error:
                pass
        return tv, R

    def _board_prediction(self, now: float | None = None):
        """给失锁帧提供短时位姿预测；返回 (rvec, tvec, rotation, age) 或 None。"""
        if (self._board_last_rvec is None
                or self._board_last_tvec is None
                or self._board_last_rotation is None):
            return None
        now = time.monotonic() if now is None else float(now)
        age = max(0.0, now - float(self._board_last_t))
        hold = max(0.1, float(self.hold_seconds))
        if age > max(hold, 0.3):
            return None
        # 常速度外推最多到 hold 窗口（0.25s 上限），并随失锁时长温和衰减
        dt = min(age, 0.25)
        decay = max(0.5, 1.0 - 0.5 * min(1.0, age / max(0.25, hold)))
        tv, R = self._predict_board_pose_from(
            self._board_last_tvec, self._board_last_rotation,
            self._board_vel_t * decay, self._board_vel_w * decay, dt)
        if not (np.isfinite(tv).all() and np.isfinite(R).all()):
            return None
        try:
            rvec = cv2.Rodrigues(R)[0]
        except cv2.error:
            return None
        return rvec, tv, R, age

    def _project_pose_metrics(self, rvec, tvec, rotation, intr):
        """把已解位姿的两个关键点/轴向投影到图像像素（work 坐标）。"""
        local_tip = np.array([0.0, 0.0, -self.tip_offset_mm], np.float64)
        origin = np.asarray(tvec, np.float64).reshape(3)
        tip_cam = np.asarray(rotation, np.float64) @ local_tip + origin
        axis_end = (np.asarray(rotation, np.float64)
                    @ np.array([0.0, 0.0, -50.0], np.float64) + tip_cam)
        r0 = np.zeros((3, 1), np.float64)
        t0 = np.zeros((3, 1), np.float64)
        pts, _ = cv2.projectPoints(
            np.asarray([origin, tip_cam, axis_end], np.float32)
            .reshape(-1, 1, 3), r0, t0, intr.matrix(), intr.dist())
        pts = pts.reshape(-1, 2)
        axis = _unit(pts[2] - pts[1])
        return pts[0], pts[1], axis

    def _accept_board_continuity(self, rvec, tvec, rotation,
                                 enabled: bool,
                                 now: float | None = None,
                                 vel_weight: float = 0.5) -> bool:
        if not enabled:
            return True
        now = time.monotonic() if now is None else float(now)
        tvec = np.asarray(tvec, np.float64).reshape(3)
        if not self._can_use_board_previous(now):
            self._remember_board_pose(rvec, tvec, rotation, now=now,
                                      vel_weight=vel_weight)
            return True
        last_t = np.asarray(self._board_last_tvec, np.float64).reshape(3)
        dt = max(0.0, now - float(self._board_last_t))
        # 1) 先按常速度预测当前位姿，和预测比较而不是和上一帧原始值比较，
        #    这样持续晃动/快速平移不会被固定阈值反复拒绝。
        pred_t, pred_R = self._predict_board_pose_from(
            self._board_last_tvec, self._board_last_rotation,
            self._board_vel_t, self._board_vel_w, dt)
        err_t = float(np.linalg.norm(tvec - pred_t))
        err_r = _axis_tilt_deg(rotation, pred_R)
        tol_t = 12.0 + 400.0 * dt      # 60fps 采集时仍有 ~20~24mm 余量
        tol_r = 8.0 + 250.0 * dt
        if err_t <= tol_t and err_r <= tol_r:
            self._remember_board_pose(rvec, tvec, rotation, now=now,
                                      vel_weight=vel_weight)
            return True

        # 2) 运动突变（起步/换向/翻转）：单帧位移按合理手速和翻转角速度
        #    做上限检查，再用“外推后的 pending 轨迹”确认第二帧，避免真运动被误杀。
        disp = float(np.linalg.norm(tvec - last_t))
        drot = _axis_tilt_deg(rotation, self._board_last_rotation)
        dt_lim = min(dt, 0.25)
        disp_lim = 12.0 + 2200.0 * max(dt_lim, 0.02)
        rot_lim = 8.0 + 1800.0 * max(dt_lim, 0.02)
        plausible = disp <= disp_lim and drot <= rot_lim
        pending_ok = False
        if (plausible
                and self._board_pending_tvec is not None
                and self._board_pending_rotation is not None):
            age_p = now - float(self._board_pending_t)
            if 0.0 < age_p <= self.continuity_max_age_s:
                dt_p = max(1e-3, float(self._board_pending_t)
                           - float(self._board_last_t))
                pvec = np.asarray(self._board_pending_tvec,
                                  np.float64).reshape(3)
                vel_pt = (pvec - last_t) / dt_p
                try:
                    dR = (np.asarray(self._board_pending_rotation,
                                     np.float64)
                          @ np.asarray(self._board_last_rotation,
                                       np.float64).T)
                    vel_pw = cv2.Rodrigues(dR)[0].reshape(3) / dt_p
                except cv2.error:
                    vel_pw = np.zeros(3)
                exp_t, exp_R = self._predict_board_pose_from(
                    pvec, self._board_pending_rotation,
                    vel_pt, vel_pw, age_p)
                e_t = float(np.linalg.norm(tvec - exp_t))
                e_r = _axis_tilt_deg(rotation, exp_R)
                prev_disp = float(np.linalg.norm(pvec - last_t))
                prev_tilt = _axis_tilt_deg(self._board_pending_rotation,
                                           self._board_last_rotation)
                tol_p_t = max(20.0, 12.0 + 0.6 * prev_disp)
                tol_p_r = max(12.0, 8.0 + 0.5 * prev_tilt)
                pending_ok = e_t <= tol_p_t and e_r <= tol_p_r
        if plausible and pending_ok:
            self._remember_board_pose(rvec, tvec, rotation, now=now,
                                      vel_weight=vel_weight)
            return True
        if plausible:
            self._board_pending_rvec = np.asarray(rvec, np.float64).copy()
            self._board_pending_tvec = tvec.copy()
            self._board_pending_rotation = np.asarray(rotation,
                                                      np.float64).copy()
            self._board_pending_t = now
            self._board_pending_count = 1
            self._last_reason_extra = (
                f"位姿跳变待确认：Δt={disp:.1f} mm，轴倾角Δ={drot:.1f}°"
                f"（1/2，roll 不参与门控）")
            return False
        self._board_pending_tvec = None
        self._board_pending_rotation = None
        self._board_pending_t = -1e9
        self._board_pending_count = 0
        self._last_reason_extra = (
            f"位姿跳变过大：Δt={disp:.1f} mm，轴倾角Δ={drot:.1f}°"
            f"（超过 {disp_lim:.0f}mm / {rot_lim:.0f}° 上限）")
        return False

    def _remember_board_pose(self, rvec, tvec, rotation,
                             now: float | None = None,
                             vel_weight: float = 0.5) -> None:
        now = time.monotonic() if now is None else float(now)
        alpha = max(0.05, min(1.0, float(vel_weight)))
        tvec = np.asarray(tvec, np.float64).reshape(3)
        rotation = np.asarray(rotation, np.float64)
        if (self._board_last_tvec is not None
                and self._board_last_rotation is not None):
            dt = now - float(self._board_last_t)
            if 1e-3 <= dt <= 1.0:
                vt = (tvec - np.asarray(self._board_last_tvec).reshape(3)) / dt
                if np.isfinite(vt).all() and float(np.linalg.norm(vt)) <= 4000.0:
                    if float(np.linalg.norm(self._board_vel_t)) <= 1e-9:
                        self._board_vel_t = vt * max(alpha, 0.5)
                    else:
                        self._board_vel_t = (alpha * vt
                                             + (1.0 - alpha) * self._board_vel_t)
                try:
                    dR = rotation @ np.asarray(
                        self._board_last_rotation, np.float64).T
                    vw = cv2.Rodrigues(dR)[0].reshape(3) / dt
                except cv2.error:
                    vw = np.zeros(3)
                if (np.isfinite(vw).all()
                        and float(np.linalg.norm(vw)) <= 40.0):
                    if float(np.linalg.norm(self._board_vel_w)) <= 1e-9:
                        self._board_vel_w = vw * max(alpha, 0.5)
                    else:
                        self._board_vel_w = (alpha * vw
                                             + (1.0 - alpha) * self._board_vel_w)
            elif dt > 1.0:
                self._board_vel_t = np.zeros(3, np.float64)
                self._board_vel_w = np.zeros(3, np.float64)
        self._board_last_rvec = np.asarray(rvec, np.float64).reshape(3, 1).copy()
        self._board_last_tvec = tvec.copy()
        self._board_last_rotation = rotation.copy()
        self._board_last_t = now
        self._board_pending_rvec = None
        self._board_pending_tvec = None
        self._board_pending_rotation = None
        self._board_pending_t = -1e9
        self._board_pending_count = 0


    # ------------------------------------------------------------ 绘制
    def draw(self, bgr: np.ndarray, loc: MarkerLocalization) -> None:
        """在原始帧上画角点/ID/轴线/尖端（ASCII，避免字体问题）。"""
        if bgr is None or loc is None:
            return
        if loc.state == "ok":
            color = (0, 255, 0)
        elif loc.state == "tracking":
            color = (255, 200, 0)
        elif loc.state == "hold":
            color = (0, 200, 255)
        else:
            color = (0, 0, 255)
        if loc.pose is not None:
            for mid, quad in loc.pose.corners:
                pts = np.asarray(quad, np.int32).reshape(-1, 1, 2)
                cv2.polylines(bgr, [pts], True, color, 2, cv2.LINE_AA)
                x, y = int(quad[:, 0].min()), int(quad[:, 1].min())
                cv2.putText(bgr, f"ID {mid}", (x, max(16, y - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
                            cv2.LINE_AA)
        if loc.tip_px is not None:
            tip = (int(round(loc.tip_px[0])), int(round(loc.tip_px[1])))
            cv2.circle(bgr, tip, 6, (255, 0, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(bgr, tip, (255, 0, 255), cv2.MARKER_CROSS, 14, 1)
            if loc.axis_px is not None:
                end = (int(round(tip[0] - loc.axis_px[0] * 60)),
                       int(round(tip[1] - loc.axis_px[1] * 60)))
                cv2.line(bgr, tip, end, (255, 0, 255), 2, cv2.LINE_AA)
        label = {
            "ok": f"MARKER OK  rms {loc.rms_px:.2f}px",
            "tracking": "MARKER TRACK",
            "hold": f"MARKER HOLD {loc.lost_frames}",
            "lost": f"MARKER LOST {loc.lost_frames}",
            "fallback": "MARKER FALLBACK",
            "off": "MARKER OFF",
        }.get(loc.state, str(loc.state).upper())
        if loc.stable:
            label += f"  STABLE {loc.samples}"
        if loc.tip_stable and loc.tip_dwell_s > 0:
            label += f"  TIP {loc.tip_dwell_s:.1f}s"
        cv2.putText(bgr, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    color, 2, cv2.LINE_AA)


# --------------------------------------------------------------------- 位姿工具
def _square_object_points(edge_mm: float) -> np.ndarray:
    h = float(edge_mm) / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0],
                     [h, -h, 0.0], [-h, -h, 0.0]], np.float32)


def _solve_pnp(obj, img, intr: Intrinsics):
    try:
        ok, rvec, tvec = cv2.solvePnP(
            np.asarray(obj, np.float32).reshape(-1, 3),
            np.asarray(img, np.float64).reshape(-1, 2),
            intr.matrix(), intr.dist(), flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not ok:
        return None
    rvec = np.asarray(rvec, np.float64).reshape(3, 1)
    tvec = np.asarray(tvec, np.float64).reshape(3, 1)
    if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        return None
    return rvec, tvec


def _solve_candidate(obj, img, intr: Intrinsics, init=None):
    """单帧 PnP 候选解；拒绝 t.z<=0、NaN 和标记背面（R[2,2]>=0）。"""
    obj = np.asarray(obj, np.float32).reshape(-1, 3)
    img = np.asarray(img, np.float64).reshape(-1, 2)
    rvec = np.zeros((3, 1), np.float64)
    tvec = np.zeros((3, 1), np.float64)
    use_guess = False
    if init is not None:
        rvec = np.asarray(init[0], np.float64).reshape(3, 1).copy()
        tvec = np.asarray(init[1], np.float64).reshape(3, 1).copy()
        use_guess = True
    try:
        ok, rvec, tvec = cv2.solvePnP(
            obj, img, intr.matrix(), intr.dist(), rvec, tvec,
            use_guess, cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not ok:
        return None
    rvec = np.asarray(rvec, np.float64).reshape(3, 1)
    tvec = np.asarray(tvec, np.float64).reshape(3, 1)
    if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        return None
    if float(tvec[2, 0]) <= 0:
        return None
    rot = cv2.Rodrigues(rvec)[0]
    # 可见标记的法线必须朝向相机：正面平行时 R[2,2]≈-1，>=0 只可能是镜像解
    if float(rot[2, 2]) >= 0:
        return None
    rms = _reproj_rms(obj, img, rvec, tvec, intr)
    return rvec, tvec, rot, float(rms)


def _reproj_rms(obj, img, rvec, tvec, intr: Intrinsics) -> float:
    pts, _ = cv2.projectPoints(
        np.asarray(obj, np.float32).reshape(-1, 3),
        rvec.reshape(3, 1), tvec.reshape(3, 1), intr.matrix(), intr.dist())
    pts = pts.reshape(-1, 2)
    img = np.asarray(img, np.float64).reshape(-1, 2)
    n = min(len(pts), len(img))
    if n == 0:
        return 999.0
    d = pts[:n] - img[:n]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def _board_residuals(markers, board: ToolBoard, intr: Intrinsics,
                     rvec, tvec) -> list:
    out = []
    for det in markers:
        definition = board.find(int(det.id))
        if definition is None:
            continue
        rms = _reproj_rms(definition.corners_mm, det.corners, rvec, tvec, intr)
        out.append({"id": int(det.id), "rms_px": float(rms), "used": True})
    return out


def _is_top_facing_marker(marker: DetectedMarker, board: ToolBoard) -> bool:
    definition = board.find(int(marker.id))
    if definition is None:
        return False
    return is_top_facing_corners(definition.corners_mm)


def _normals_face_camera(markers, board: ToolBoard, rotation,
                         tvec) -> bool:
    """参与求解的标记法线必须朝向相机；镜像解会被拒绝。"""
    rot = np.asarray(rotation, np.float64)
    t = np.asarray(tvec, np.float64).reshape(3)
    for marker in markers:
        definition = board.find(int(marker.id))
        if definition is None:
            continue
        n = marker_normal(definition.corners_mm)
        if float(np.linalg.norm(n)) < 1e-9:
            continue
        n_cam = rot @ n
        center = rot @ np.asarray(definition.center_mm, np.float64) + t
        pl = float(np.linalg.norm(center))
        if pl > 1e-6 and float(np.dot(n_cam, center)) > 0.1 * pl:
            return False
    return True


def _unit(vec) -> tuple:
    arr = np.asarray(vec, np.float64).reshape(-1)
    n = float(np.linalg.norm(arr))
    if n < 1e-9:
        return (0.0, 1.0)
    return (float(arr[0] / n), float(arr[1] / n))


def _confidence(pose: MarkerPose, min_edge: float) -> float:
    rms = max(0.0, float(pose.reproj_rms_px))
    conf = 1.0 / (1.0 + max(0.0, rms - 0.3) * 1.5)
    if pose.degraded:
        conf *= 0.7
    if pose.edge_px < min_edge * 1.5:
        conf *= 0.85
    return float(np.clip(conf, 0.0, 1.0))


def _frame_diagnostics(gray: np.ndarray | None) -> dict:
    """无检测时的画面诊断（暗/高光/模糊），用于中文排查提示。"""
    if gray is None or getattr(gray, "size", 0) == 0:
        return {}
    try:
        # 诊断只用于给提示：>1280 宽先按面积缩到 1280，避免每帧全分辨率 Laplacian
        small = gray
        if gray.shape[1] > 1280:
            s = 1280.0 / float(gray.shape[1])
            small = cv2.resize(gray, (1280, int(round(gray.shape[0] * s))),
                               interpolation=cv2.INTER_AREA)
        mean = float(small.mean())
        bright = float((small >= 245).mean())
        lap = float(cv2.Laplacian(small, cv2.CV_64F).var())
    except cv2.error:
        return {}
    hints = []
    if mean < 40:
        hints.append("画面过暗：屏幕变暗/曝光过短")
    # 白纸/金属亮面本身就会大面积 >245，不能一律当反光；
    # 只有“亮斑占比中等”才提示直射/反光。
    if 0.08 < bright < 0.45:
        hints.append("高光面积大：灯光直射/反光")
    if lap < 40:
        hints.append("画面模糊：抖动/曝光过长")
    return {"mean": round(mean, 1), "bright_ratio": round(bright, 4),
            "lap_var": round(lap, 1),
            "hint": "；".join(hints) if hints else ""}


def workspace_root() -> Path:
    try:
        from .runtime import workspace_root as _wr
        return Path(_wr())
    except Exception:                                 # noqa: BLE001
        return Path(__file__).resolve().parents[1]

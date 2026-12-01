"""把配置台（``config/studio.json``）的框同步到主程序标定（``config/calib/*.json``）。

主程序检测用的是 ``Calibration`` 里的 ROI 组（工件平面 / 四角 / 长边 / 焊环），
配置台用的是 ``StudioConfig`` 里的区域组。二者本来就来自同一份 roi.json，
这里按**名称 / 行列号**做显式映射，而不是靠顺序猜：

* 工件平面  ← ``studio.vision.board_quad``（没设则保留标定原值）
* 四角      ← 区域名与标定名相同（左上螺丝 / 右上螺丝 / 左下螺丝 / 右下螺丝）
* 长边      ← 「远长边」「近长边」前缀匹配；贴纸组优先于刮拉组
* 焊环      ← 区域名「第N行第M列」→ 标定 extra.row/col（0 基）
* 吸尘/接触 标定里没有对应组，跳过并在报告里说明

坐标全部是参考帧原始像素，不做缩放换算。写盘前会保留一份 ``.bak``。
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .config import Calibration
from .studio_core import StudioConfig

_RING_RE = re.compile(r"第\s*(\d+)\s*行\s*第\s*(\d+)\s*列")


@dataclass
class SyncReport:
    """一次同步的结果，用于界面提示 / 测试断言。"""

    updated: dict = field(default_factory=dict)     # 中文组名 -> 更新数量
    skipped: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    reference_changed: bool = False
    rectified_changed: bool = False
    frame_size_changed: bool = False
    path: str = ""

    def add(self, label: str, n: int = 1) -> None:
        self.updated[label] = self.updated.get(label, 0) + int(n)

    def ok(self) -> bool:
        return bool(self.updated or self.reference_changed
                    or self.rectified_changed or self.frame_size_changed)

    def summary(self) -> str:
        parts = [f"{k} {v}" for k, v in self.updated.items()]
        head = ("已更新 " + "、".join(parts)) if parts else "没有框需要更新"
        if self.reference_changed:
            head += "；参考帧时间已同步"
        if self.rectified_changed:
            head += "；矫正图尺寸已同步"
        if self.frame_size_changed:
            head += "；参考帧尺寸已同步"
        if self.skipped:
            head += f"；跳过 {len(self.skipped)} 项"
        return head


# --------------------------------------------------------------------- 小工具
def _quad(points) -> list | None:
    """统一成 4x2 的圆整点集；不是 4 点返回 None。"""
    try:
        pts = [[round(float(x), 1), round(float(y), 1)] for x, y in points]
    except (TypeError, ValueError):
        return None
    return pts if len(pts) == 4 else None


def _center(points) -> list:
    pts = [[float(x), float(y)] for x, y in points]
    return [round(sum(p[0] for p in pts) / len(pts), 1),
            round(sum(p[1] for p in pts) / len(pts), 1)]


def _same_quad(a, b, tol: float = 0.05) -> bool:
    if not a or not b or len(a) != len(b):
        return False
    return all(abs(float(x1) - float(x2)) <= tol and abs(float(y1) - float(y2)) <= tol
               for (x1, y1), (x2, y2) in zip(a, b))


# --------------------------------------------------------------------- 匹配
def _match_corner(studio: StudioConfig, name: str, index: int, total: int):
    """按名称匹配四角；匹配不到时回落到「螺丝/角」组里同序号区域。"""
    regions = studio.regions
    for r in regions:
        if r.name == name:
            return r
    for r in regions:
        if name in r.name or r.name in name:
            return r
    for g in studio.groups.values():
        if "螺丝" in g.name or "角" in g.name:
            rs = studio.regions_of(g.id)
            if len(rs) == total and 0 <= index < len(rs):
                return rs[index]
    return None


def _match_edge(studio: StudioConfig, name: str):
    """「远长边」/「近长边」前缀匹配；贴纸组（change）优先于刮拉组。"""
    cands = [r for r in studio.regions
             if r.name.startswith(name) or name in r.name]
    if not cands:
        return None
    def rank(r):
        block = studio.groups[r.group].block if r.group in studio.groups else ""
        return 0 if block == "change" else (1 if block == "checkpoint" else 2)
    cands.sort(key=rank)
    return cands[0]


def _ring_map(studio: StudioConfig) -> tuple[dict, list]:
    """(row, col) -> Region；row/col 从「第N行第M列」解析成 0 基。"""
    out: dict = {}
    dup = []
    for r in studio.regions:
        m = _RING_RE.search(r.name or "")
        if not m:
            continue
        key = (int(m.group(1)) - 1, int(m.group(2)) - 1)
        if key in out:
            dup.append(r.name)
        else:
            out[key] = r
    return out, dup


# --------------------------------------------------------------------- 主入口
def same_reference(a: str | Path, b: str | Path) -> bool:
    """两张参考帧是否指向同一文件（路径解析失败时退回字符串比较）。"""
    try:
        return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()
    except Exception:
        return str(a) == str(b)


def sync_studio_to_calibration(studio: StudioConfig, calib: Calibration, *,
                               frame_size=None,
                               update_reference: bool = True,
                               camera_id: str | None = None,
                               require_reference_match: bool = True) -> SyncReport:
    """把 studio 的几何写进 calib 的指定视角（原地修改 calib，不写盘）。"""
    rep = SyncReport()
    view = calib.view(camera_id)
    if view is None:
        rep.warnings.append(
            f"标定 {calib.id} 没有视角 {camera_id!r}；请先在工位页为该相机创建视角。")
        rep.skipped.append("缺少标定视角，未写入任何几何")
        return rep

    # 0) 参考帧必须一致：ROI 坐标都是“参考帧像素”，不同帧的坐标不能混写。
    # 图片参考帧模式没有时间概念，改用 frame_size 校验。
    image_mode = bool(str(getattr(studio, "reference_image", "") or "").strip())
    if (not image_mode
            and abs(float(studio.reference_time) - float(view.reference_time)) > 1e-3):
        rep.warnings.append(
            f"参考帧时间不一致（配置台 {studio.reference_time:.2f}s / 标定 "
            f"{view.reference_time:.2f}s）：ROI 属于不同帧，已跳过同步。"
            "请先把配置台参考帧改成与标定一致，或重新标定后再同步。")
        rep.skipped.append("参考帧不一致，未写入任何几何")
        return rep
    if image_mode and require_reference_match:
        src_ref = str(getattr(studio, "reference_image", "") or "")
        dst_ref = str(getattr(view, "reference_image", "") or "")
        if src_ref and dst_ref and not same_reference(src_ref, dst_ref):
            rep.warnings.append(
                f"配置台参考帧与视角 {view.camera_id} 的参考帧不一致：\n"
                f"  配置台：{src_ref}\n  标定：{dst_ref}\n"
                "区域集是全局的，继续写会把其他相机的框写进本视角；已跳过。")
            rep.skipped.append("参考帧属于其他视角，未写入任何几何")
            return rep

    # 1) 工件平面
    board = _quad(studio.vision.board_quad) if len(studio.vision.board_quad or []) == 4 else None
    if board:
        group = view.group("main_board")
        if group and group.rois:
            if not _same_quad(group.rois[0].quad, board):
                group.rois[0].quad = board
                rep.add("工件平面")
        else:
            rep.warnings.append("标定里没有 main_board 组，工件平面未同步")
    else:
        rep.skipped.append("工件平面：配置台未设置顶面四点，保留标定原值")

    # 2) 四角
    cg = view.group("corners")
    if cg:
        total = len(cg.rois)
        for i, roi in enumerate(cg.rois):
            r = _match_corner(studio, roi.name, i, total)
            q = _quad(r.points) if r is not None else None
            if q:
                if not _same_quad(roi.quad, q):
                    roi.quad = q
                    rep.add("四角")
            else:
                rep.skipped.append(f"四角：未找到「{roi.name}」对应的配置台区域")

    # 3) 长边
    eg = view.group("long_edges")
    if eg:
        for roi in eg.rois:
            r = _match_edge(studio, roi.name)
            q = _quad(r.points) if r is not None else None
            if q:
                if not _same_quad(roi.quad, q):
                    roi.quad = q
                    rep.add("长边")
                geoms = [_quad(x.points) for x in studio.regions
                         if x.name.startswith(roi.name) or roi.name in x.name]
                geoms = [g for g in geoms if g]
                if len(geoms) > 1 and not all(_same_quad(g, geoms[0]) for g in geoms[1:]):
                    rep.warnings.append(
                        f"长边「{roi.name}」在配置台里有多套不同几何，已采用贴纸组")
            else:
                rep.skipped.append(f"长边：未找到「{roi.name}」对应的配置台区域")

    # 4) 焊环
    rg = view.group("weld_rings")
    if rg:
        ring_map, dup = _ring_map(studio)
        if dup:
            rep.warnings.append("焊环区域名有重复行列：" + "、".join(dup[:5]))
        if not ring_map:
            rep.warnings.append("配置台里没有「第N行第M列」命名的焊环区域，焊环未同步")
        else:
            for roi in rg.rois:
                row = int(roi.extra.get("row", -1))
                col = int(roi.extra.get("col", -1))
                r = ring_map.get((row, col))
                q = _quad(r.points) if r is not None else None
                if q:
                    if not _same_quad(roi.quad, q):
                        roi.quad = q
                        rep.add("焊环")
                    roi.extra["center"] = _center(q)
                else:
                    rep.skipped.append(f"焊环：未找到 R{row}C{col} 对应的配置台区域")
            calib_keys = {(int(x.extra.get("row", -1)), int(x.extra.get("col", -1)))
                          for x in rg.rois}
            extra = set(ring_map) - calib_keys
            if extra:
                rep.warnings.append(f"配置台有 {len(extra)} 个焊环在标定里没有对应行列")

    # 5) 参考信息
    if list(view.rectified_size) != [int(v) for v in studio.rectified_size]:
        view.rectified_size = (int(studio.rectified_size[0]),
                               int(studio.rectified_size[1]))
        rep.rectified_changed = True
    if frame_size:
        fs = (int(frame_size[0]), int(frame_size[1]))
        if tuple(view.frame_size) != fs:
            old_fs = tuple(view.frame_size)
            view.frame_size = fs
            rep.frame_size_changed = True
            rep.warnings.append(
                f"参考帧尺寸不同（配置台 {fs[0]}x{fs[1]} / 标定 "
                f"{old_fs[0]}x{old_fs[1]}），已按配置台更新；"
                "如果换了分辨率，请确认 ROI 仍是同一套像素坐标")
    if image_mode:
        new_ref = str(studio.reference_image)
        if str(view.reference_image or "") != new_ref:
            view.reference_image = new_ref
            rep.reference_changed = True
            rep.warnings.append(
                f"已把视角 {view.camera_id} 的参考帧图片设为 {new_ref}")
    return rep


def save_calibration(store, calib: Calibration, backup: bool = True) -> Path:
    """写回标定，保留一份 ``.bak``；路径由 ConfigStore 的 calib 目录决定。"""
    path = Path(store.calib_dir) / f"{calib.id}.json"
    if backup and path.exists():
        try:
            shutil.copy2(path, path.with_suffix(".json.bak"))
        except OSError:
            pass
    return store.save_calibration(calib)


def apply_studio_sync(studio: StudioConfig, calib: Calibration, store, *,
                      frame_size=None, update_reference: bool = True,
                      camera_id: str | None = None,
                      require_reference_match: bool = True) -> SyncReport:
    """同步 + 写盘，返回报告（``report.path`` 为写入路径）。"""
    rep = sync_studio_to_calibration(studio, calib, frame_size=frame_size,
                                     update_reference=update_reference,
                                     camera_id=camera_id,
                                     require_reference_match=require_reference_match)
    if rep.ok():
        rep.path = str(save_calibration(store, calib))
    return rep

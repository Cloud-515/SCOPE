"""相机标记定位配置对话框（ArUco / AprilTag）。

对应 CameraConfig.marker + intrinsics/hfov_deg。界面只负责“改配置 + 抓一帧
看检测结果”，真正的检测算法在 scope/marker_tool.py。

关键约定（与 C# 调试台一致）：
- edge_mm 是卡尺实测的“黑色边框外沿”边长，不是名义值；
- single 模式：tip_offset_mm 是标记中心到工具尖端的轴向距离（沿标记 -Z）；
- board 模式：toolboard.json 的原点就是工具底部中心；
- 标记必须在原始帧上检测，所以测试预览用的也是原始帧。
"""
from __future__ import annotations

import os
from dataclasses import asdict, is_dataclass
from pathlib import Path

import cv2
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..services.jobs import JobRunner
from ..widgets.video_view import VideoView
from .source_dialog import grab_frame

try:
    from scope.marker_tool import (CROWN_PRESET_ORDER, CROWN_PRESETS,
                                   FAMILIES, MarkerToolLocalizer,
                                   crown_board_file, family_info)
except Exception:                                     # noqa: BLE001
    FAMILIES = {}
    CROWN_PRESETS = {}
    CROWN_PRESET_ORDER = ()
    MarkerToolLocalizer = None

    def family_info(key):                              # type: ignore
        return {"display": str(key), "dictionary": "", "max_id": 49}

    def crown_board_file(key, family=None):            # type: ignore
        return ""


ROLE_ITEMS = (
    ("shadow（只记录/HUD，不参与判定）", "shadow"),
    ("gate（参与吸尘空间门控）", "gate"),
    ("primary（尖端唯一来源，电批）", "primary"),
)


def _grab_marker_test_frame(cam_settings: dict):
    """抓测试帧；返回 (frame, error)。海康源走 MVS，其余走 OpenCV。"""
    settings = dict(cam_settings or {})
    src = str(settings.get("source") or "file")
    if src == "hik":
        try:
            from scope.hik_capture import probe_hik_capture
        except Exception as exc:                      # noqa: BLE001
            return None, f"海康采集模块不可用：{exc}"
        result = probe_hik_capture(settings, preview=True, timeout_s=2.5)
        info = result.get("info") or {}
        frame = result.get("frame")
        if frame is None:
            return None, (str(info.get("error") or "")
                          or "海康相机抓帧失败（检查相机是否被占用/曝光/触发方式）")
        return frame, ""
    if src == "device":
        frame = grab_frame(int(settings.get("device_index") or 0), True)
    elif src == "rtsp":
        frame = grab_frame(str(settings.get("rtsp") or ""), True)
    else:
        frame = grab_frame(str(settings.get("fallback_file") or ""), False)
    if frame is None:
        return None, "抓不到画面（相机被占用/文件不存在/RTSP 超时）"
    return frame, ""


def _job_marker_test(ctx, settings, cam_settings):
    """后台：抓一帧 → 跑定位 → 返回 (定位结果, 说明, 标注图)。"""
    frame, err = _grab_marker_test_frame(cam_settings)
    if frame is None:
        return {"error": err or "抓不到画面"}
    if MarkerToolLocalizer is None:
        return {"error": "marker_tool 模块不可用"}
    loc = MarkerToolLocalizer(settings,
                              frame_size=(frame.shape[1], frame.shape[0]))
    if not loc.enabled:
        return {"error": loc.disabled_reason or "标记配置无效"}
    res = loc.locate(frame)
    canvas = frame.copy()
    try:
        loc.draw(canvas, res)
    except Exception:                                 # noqa: BLE001
        pass
    return {"loc": res, "canvas": canvas, "info": loc.info()}


class MarkerDialog(QDialog):
    def __init__(self, cam, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"标记定位 — {getattr(cam, 'name', '') or cam.id}")
        self.setMinimumWidth(620)
        self.cam = cam
        self.settings = dict(getattr(cam, "marker", {}) or {})
        self._job = JobRunner(self)
        self._build()
        self._load()
        self._job.started.connect(lambda _n: self.lbl_status.setText("抓帧测试中…"))
        self._job.finished.connect(self._on_test_done)
        self._job.failed.connect(
            lambda _n, msg: self.lbl_status.setText(f"测试失败：{msg.splitlines()[0]}"))

    # ------------------------------------------------------------ 界面
    def _build(self) -> None:
        root = QVBoxLayout(self)
        form = QFormLayout()

        self.ck_enable = QCheckBox("启用标记定位（默认关闭）")
        form.addRow("开关", self.ck_enable)

        self.cb_role = QComboBox()
        for label, value in ROLE_ITEMS:
            self.cb_role.addItem(label, value)
        form.addRow("参与方式", self.cb_role)

        self.cb_tool = QComboBox()
        self.cb_tool.setEditable(True)
        self.cb_tool.addItems(["vacuum", "driver"])
        form.addRow("工具", self.cb_tool)

        self.cb_pose = QComboBox()
        self.cb_pose.addItem("single（单个标记 + 尖端偏移）", "single")
        self.cb_pose.addItem("board（环绕多标记 Board）", "board")
        form.addRow("位姿模式", self.cb_pose)

        self.cb_family = QComboBox()
        for key, info in (FAMILIES or {}).items():
            self.cb_family.addItem(f"{info['display']} ({info['dictionary']})",
                                   key)
        form.addRow("标记家族", self.cb_family)

        self.sp_id = QSpinBox()
        self.sp_id.setRange(0, 999)
        form.addRow("单标记 ID", self.sp_id)

        self.sp_edge = QDoubleSpinBox()
        self.sp_edge.setRange(0.0, 2000.0)
        self.sp_edge.setDecimals(2)
        self.sp_edge.setSuffix(" mm")
        self.sp_edge.setToolTip("卡尺实测的黑色边框外沿边长，不是名义值")
        form.addRow("标记边长", self.sp_edge)

        self.sp_tip = QDoubleSpinBox()
        self.sp_tip.setRange(-2000.0, 2000.0)
        self.sp_tip.setDecimals(1)
        self.sp_tip.setSuffix(" mm")
        self.sp_tip.setToolTip(
            "尖端相对标记/Board 原点的轴向距离；正值沿 -Z（朝工具尖端/工作端）。"
            "single=标记中心到尖端；board=帽底边中心到批头尖（0=原点即尖端）。")
        form.addRow("尖端偏移", self.sp_tip)

        row_board = QWidget()
        hb = QHBoxLayout(row_board)
        hb.setContentsMargins(0, 0, 0, 0)
        self.ed_board = QLineEdit()
        self.ed_board.setPlaceholderText("config/tools/driver_board.json")
        btn_board = QPushButton("选择…")
        btn_board.clicked.connect(self._pick_board)
        hb.addWidget(self.ed_board, 1)
        hb.addWidget(btn_board)
        form.addRow("Board 文件", row_board)

        self.cb_crown = QComboBox()
        self.cb_crown.addItem("自定义 / 手选 Board 文件", "")
        for key in (CROWN_PRESET_ORDER or tuple(CROWN_PRESETS)):
            preset = CROWN_PRESETS.get(key)
            if not preset:
                continue
            self.cb_crown.addItem(str(preset.get("label") or key), key)
        self.cb_crown.setToolTip(
            "选择六棱台帽版本，自动填入对应角度的 Board 文件（45°/52°/60°）；"
            "Board 字典跟随上方「标记家族」（ArUco / AprilTag 均可）。"
            "实测尺寸与标称不同或使用自定义 Board 时选“自定义”。")
        self.cb_crown.currentIndexChanged.connect(self._on_crown_changed)
        form.addRow("六棱台帽", self.cb_crown)
        self.ed_board.textEdited.connect(lambda _t: self._sync_crown_combo())
        self.cb_family.currentIndexChanged.connect(self._on_family_changed)

        row_intr = QWidget()
        hi = QHBoxLayout(row_intr)
        hi.setContentsMargins(0, 0, 0, 0)
        self.ed_intr = QLineEdit()
        self.ed_intr.setPlaceholderText(
            "config/calib/camera_CAM1.json（空=按 HFOV 近似）")
        btn_intr = QPushButton("选择…")
        btn_intr.clicked.connect(self._pick_intrinsics)
        hi.addWidget(self.ed_intr, 1)
        hi.addWidget(btn_intr)
        form.addRow("相机内参", row_intr)

        self.sp_hfov = QDoubleSpinBox()
        self.sp_hfov.setRange(10.0, 170.0)
        self.sp_hfov.setDecimals(1)
        self.sp_hfov.setSuffix(" °")
        self.sp_hfov.setToolTip("没有 camera.json 时按水平视场角估算内参")
        form.addRow("HFOV", self.sp_hfov)

        self.sp_min_edge = QDoubleSpinBox()
        self.sp_min_edge.setRange(4.0, 400.0)
        self.sp_min_edge.setDecimals(0)
        self.sp_min_edge.setSuffix(" px")
        form.addRow("最小标记边长", self.sp_min_edge)

        self.sp_max_rms = QDoubleSpinBox()
        self.sp_max_rms.setRange(0.1, 20.0)
        self.sp_max_rms.setDecimals(2)
        self.sp_max_rms.setSuffix(" px")
        form.addRow("最大重投影 RMS", self.sp_max_rms)

        self.sp_lost = QSpinBox()
        self.sp_lost.setRange(0, 120)
        self.sp_lost.setSuffix(" 帧")
        self.sp_lost.setToolTip("连续丢失多少帧内沿用上一尖端（hold）")
        form.addRow("保持帧数", self.sp_lost)

        self.sp_fallback = QSpinBox()
        self.sp_fallback.setRange(0, 600)
        self.sp_fallback.setSuffix(" 帧")
        self.sp_fallback.setToolTip("超过多少帧判定回退视觉/音频")
        form.addRow("回退帧数", self.sp_fallback)

        self.ck_only_active = QCheckBox("只在对应工步激活时运行（省 CPU）")
        form.addRow("运行时机", self.ck_only_active)

        self.ed_apply = QLineEdit()
        self.ed_apply.setPlaceholderText("dust_coverage")
        self.ed_apply.setToolTip("允许使用标记尖端的检测方式，多个用逗号分隔")
        form.addRow("适用检测方式", self.ed_apply)

        root.addLayout(form)

        row_test = QWidget()
        ht = QHBoxLayout(row_test)
        ht.setContentsMargins(0, 0, 0, 0)
        self.btn_test = QPushButton("抓一帧测试")
        self.btn_test.clicked.connect(self._test)
        self.lbl_status = QLabel("未测试")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setProperty("role", "dim")
        ht.addWidget(self.btn_test)
        ht.addWidget(self.lbl_status, 1)
        root.addWidget(row_test)

        self.view = VideoView()
        self.view.setMinimumHeight(260)
        root.addWidget(self.view, 1)

        hint = QLabel(
            "标记必须完整可见（不能被手/机身遮住），打印标记要用哑光纸；"
            "手机屏只用于台架验证。single 模式需要卡尺实测边长；"
            "六棱台帽选内置 45°/52°/60° 会自动填入对应 Board，"
            "实测尺寸不同请重新生成 Board 后手选。")
        hint.setWordWrap(True)
        hint.setProperty("role", "dim")
        root.addWidget(hint)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    # ------------------------------------------------------------ 载入/写回
    def _load(self) -> None:
        s = self.settings
        self.ck_enable.setChecked(bool(s.get("enable",
                                            s.get("enabled", False))))
        role = str(s.get("role") or "shadow").lower()
        idx = self.cb_role.findData(role)
        self.cb_role.setCurrentIndex(max(0, idx))
        self.cb_tool.setCurrentText(str(s.get("tool") or "vacuum"))
        pose = str(s.get("pose") or "single").lower()
        self.cb_pose.setCurrentIndex(max(0, self.cb_pose.findData(pose)))
        fam = str(s.get("family") or "aruco4x4_50")
        fidx = self.cb_family.findData(fam)
        if fidx < 0:
            fidx = self.cb_family.findText(family_info(fam)["display"])
        self.cb_family.setCurrentIndex(max(0, fidx))
        self.sp_id.setValue(int(s.get("id") or 0))
        self.sp_edge.setValue(float(s.get("edge_mm") or 0.0))
        self.sp_tip.setValue(float(s.get("tip_offset_mm") or 0.0))
        self.ed_board.setText(str(s.get("board_file") or ""))
        self._sync_crown_combo()
        self.ed_intr.setText(str(getattr(self.cam, "intrinsics", "") or ""))
        self.sp_hfov.setValue(float(getattr(self.cam, "hfov_deg", 60.0) or 60.0))
        self.sp_min_edge.setValue(float(s.get("min_edge_px") or 20.0))
        self.sp_max_rms.setValue(float(s.get("max_reproj_px") or 2.0))
        self.sp_lost.setValue(int(s.get("lost_frames") or 10))
        self.sp_fallback.setValue(int(s.get("fallback_after") or 15))
        self.ck_only_active.setChecked(bool(s.get("only_active", True)))
        apply_to = s.get("apply_to") or ["dust_coverage"]
        if isinstance(apply_to, (list, tuple)):
            apply_to = ",".join(str(v) for v in apply_to)
        self.ed_apply.setText(str(apply_to))

    def collect(self) -> dict:
        return {
            "enable": bool(self.ck_enable.isChecked()),
            "role": str(self.cb_role.currentData() or "shadow"),
            "tool": str(self.cb_tool.currentText() or "vacuum").strip(),
            "pose": str(self.cb_pose.currentData() or "single"),
            "family": str(self.cb_family.currentData() or "aruco4x4_50"),
            "id": int(self.sp_id.value()),
            "edge_mm": float(self.sp_edge.value()),
            "tip_offset_mm": float(self.sp_tip.value()),
            "board_file": self.ed_board.text().strip(),
            "intrinsics": self.ed_intr.text().strip(),
            "hfov_deg": float(self.sp_hfov.value()),
            "min_edge_px": float(self.sp_min_edge.value()),
            "max_reproj_px": float(self.sp_max_rms.value()),
            "lost_frames": int(self.sp_lost.value()),
            "fallback_after": int(self.sp_fallback.value()),
            "only_active": bool(self.ck_only_active.isChecked()),
            "apply_to": [v.strip() for v in self.ed_apply.text().split(",")
                         if v.strip()],
        }

    def _accept(self) -> None:
        data = self.collect()
        if data["enable"]:
            if data["pose"] == "single" and data["edge_mm"] <= 0:
                QMessageBox.warning(self, "标记定位",
                                    "single 模式必须填卡尺实测的标记边长。")
                return
            if data["pose"] == "board" and not data["board_file"]:
                QMessageBox.warning(self, "标记定位",
                                    "board 模式必须选择 toolboard.json。")
                return
            if (data["pose"] == "board"
                    and not os.path.isfile(self._abs(data["board_file"]))):
                QMessageBox.warning(self, "标记定位",
                                    f"Board 文件不存在：{data['board_file']}")
                return
        intr = data.pop("intrinsics", "")
        hfov = float(data.pop("hfov_deg", 60.0))
        # 合并而不是覆盖：保留对话框没有暴露的高级键（stable_*/corner_smooth 等）
        merged = dict(self.settings)
        merged.update(data)
        merged.pop("intrinsics", None)
        merged.pop("hfov_deg", None)
        self.cam.marker = merged
        self.cam.intrinsics = intr
        self.cam.hfov_deg = hfov
        self.accept()

    # ------------------------------------------------------------ 测试
    def _test(self) -> None:
        data = self.collect()
        try:
            cam_settings = asdict(self.cam) if is_dataclass(self.cam) else {}
        except Exception:                             # noqa: BLE001
            cam_settings = {}
        if not cam_settings:
            cam_settings = {
                "source": str(getattr(self.cam, "source", "file") or "file"),
                "device_index": int(getattr(self.cam, "device_index", 0) or 0),
                "rtsp": str(getattr(self.cam, "rtsp", "") or ""),
                "fallback_file": str(getattr(self.cam, "fallback_file", "") or ""),
                "hik_serial": str(getattr(self.cam, "hik_serial", "") or ""),
                "exposure_us": float(getattr(self.cam, "exposure_us", 0.0) or 0.0),
                "gain_db": float(getattr(self.cam, "gain_db", 0.0) or 0.0),
                "width": int(getattr(self.cam, "width", 0) or 0),
                "height": int(getattr(self.cam, "height", 0) or 0),
                "fps": float(getattr(self.cam, "fps", 0.0) or 0.0),
            }
        self.btn_test.setEnabled(False)
        if not self._job.start("标记测试", _job_marker_test, data,
                               cam_settings):
            self.btn_test.setEnabled(True)
            self.lbl_status.setText("上一个测试还没结束")

    def _on_test_done(self, _name: str, result) -> None:
        self.btn_test.setEnabled(True)
        if not result:
            self.lbl_status.setText("测试无结果")
            return
        if result.get("error"):
            self.lbl_status.setText(str(result["error"]))
            return
        loc = result["loc"]
        self.view.set_frame(result["canvas"])
        tip = getattr(loc, "tip_px", None)
        tip_txt = (f"  tip=({float(tip[0]):.0f},{float(tip[1]):.0f})"
                   if tip is not None else "")
        self.lbl_status.setText(
            f"{result.get('info', '')}  ·  state={loc.state}  "
            f"rms={loc.rms_px:.2f}px  edge={loc.edge_px:.0f}px"
            f"{tip_txt}  ids={loc.ids}  {loc.reason or ''}")

    # ------------------------------------------------------------ 六棱台帽
    def _on_crown_changed(self, _index: int) -> None:
        key = self.cb_crown.currentData()
        preset = CROWN_PRESETS.get(key) if key else None
        if not preset:
            return
        pose_idx = self.cb_pose.findData("board")
        if pose_idx >= 0:
            self.cb_pose.setCurrentIndex(pose_idx)
        self.cb_tool.setCurrentText("driver")
        family = str(self.cb_family.currentData() or "aruco4x4_50")
        path = crown_board_file(key, family) or str(
            preset.get("board_file") or "")
        self.ed_board.setText(path)

    def _on_family_changed(self, _index: int) -> None:
        """选中的六棱台帽跟随标记家族切换对应字典的 Board 文件。"""
        key = self.cb_crown.currentData()
        if not key or key not in CROWN_PRESETS:
            return
        family = str(self.cb_family.currentData() or "aruco4x4_50")
        path = crown_board_file(key, family)
        if path:
            self.ed_board.setText(path)

    def _sync_crown_combo(self) -> None:
        """Board 路径与内置帽版本任一字典版本一致时选中该角度，否则自定义。"""
        current = self._norm_path(self.ed_board.text())
        idx = 0
        if current:
            for i in range(1, self.cb_crown.count()):
                key = self.cb_crown.itemData(i)
                preset = CROWN_PRESETS.get(key) if key else None
                if not preset:
                    continue
                files = set((preset.get("board_files") or {}).values())
                if preset.get("board_file"):
                    files.add(preset["board_file"])
                if any(self._norm_path(f) == current for f in files if f):
                    idx = i
                    break
        self.cb_crown.blockSignals(True)
        self.cb_crown.setCurrentIndex(idx)
        self.cb_crown.blockSignals(False)

    @staticmethod
    def _norm_path(path) -> str:
        text = str(path or "").strip()
        if not text:
            return ""
        try:
            from scope.marker_tool import workspace_root
            p = Path(text)
            if not p.is_absolute():
                p = workspace_root() / p
            return os.path.normcase(os.path.normpath(str(p.resolve())))
        except Exception:                             # noqa: BLE001
            return os.path.normcase(os.path.normpath(text))

    # ------------------------------------------------------------ 路径
    def _pick_board(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 toolboard.json", os.path.dirname(self._abs(
                self.ed_board.text() or ".")), "JSON (*.json)")
        if path:
            self.ed_board.setText(path)
            self._sync_crown_combo()

    def _pick_intrinsics(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 camera.json", os.path.dirname(self._abs(
                self.ed_intr.text() or ".")), "JSON (*.json)")
        if path:
            self.ed_intr.setText(path)

    @staticmethod
    def _abs(path: str) -> str:
        path = str(path or "").strip()
        if not path:
            return ""
        if os.path.isabs(path):
            return path
        try:
            from scope.marker_tool import workspace_root
            return str(workspace_root() / path)
        except Exception:                             # noqa: BLE001
            return os.path.abspath(path)

"""运行根目录解析：源码运行与 PyInstaller 单文件 exe 共用。

两个 GUI 都大量使用 ``config/...``、``参考视频.mp4`` 这类相对路径。打包成
``--onefile`` 后 ``__file__`` 指向临时解包目录（``_MEIPASS``），不能再用它推
项目根；这里统一按下面的顺序找“工作区根目录”，并把它设为当前目录：

1. 环境变量 ``SCOPE_HOME``（显式指定，优先级最高）；
2. 打包运行：exe 所在目录 → 上一级 → 上两级（覆盖 ``项目/dist/app.exe``）；
3. 源码运行：从 ``scope/runtime.py`` 往上找含 ``config/`` 或参考视频的目录；
4. 兜底：当前工作目录（打包时为 exe 目录）。

找到根目录后 ``prepare()`` 会 ``chdir`` 过去并把它放进 ``sys.path``，这样
配置、视频、``yolov8n.onnx`` 等相对路径在源码和 exe 下行为一致。
"""
from __future__ import annotations

import json
import os
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

_VIDEO_MARKER = "参考视频.mp4"
_CRED_RE = re.compile(r"(?i)(//)[^/@\s]+@")


def redact_url(text: str) -> str:
    """给日志/记录/界面用的脱敏文本：去掉 RTSP 账号密码和 token 参数。"""
    out = _CRED_RE.sub(r"\1***@", str(text or ""))
    out = re.sub(r"(?i)\b(token|password|passwd|pwd)=([^&\s]+)",
                 lambda m: f"{m.group(1)}=***", out)
    return out


def _looks_like_workspace(path: Path) -> bool:
    """含配置数据目录或参考视频，就认为是可用的工作区根目录。

    注意不能只看 ``config/`` 是否存在：``scope/config`` 是配置层代码包，
    也是 ``config`` 目录，会把它自己的父目录误判成工作区。
    """
    try:
        config = path / "config"
        return ((config / "stations").is_dir()
                or (config / "app.json").is_file()
                or (path / _VIDEO_MARKER).is_file())
    except OSError:
        return False


def _has_calib_rois(path: Path) -> bool:
    """标定里至少有一个非空 ROI 组；用于区分“真实工作区”和自动生成的空配置。"""
    calib_dir = path / "config" / "calib"
    if not calib_dir.is_dir():
        return False
    for file in calib_dir.glob("*.json"):
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for view in data.get("views") or []:
            for group in view.get("groups") or []:
                if group.get("rois"):
                    return True
        for group in data.get("groups") or []:      # 旧版顶层 groups
            if group.get("rois"):
                return True
    return False


def _workspace_score(path: Path) -> int:
    """工作区完整度：-1=不像工作区；越大越像有生产配置。

    打包版不能只看“有没有 config 目录”：onedir 首次运行会在 exe 旁边
    生成一套空默认配置（CAM1 没有 ROI），如果直接选它，就会盖住上层
    真正的项目根。这里用 roi.json / 标定 ROI / 工位数量打分，空默认
    配置分数低，真实工作区分数高；同分时选更近的目录。
    """
    if not _looks_like_workspace(path):
        return -1
    config = path / "config"
    score = 0
    if (config / "app.json").is_file():
        score += 1
    if (config / "roi.json").is_file():
        score += 4
    stations = config / "stations"
    if stations.is_dir() and any(stations.glob("*.json")):
        score += 1
    if _has_calib_rois(path):
        score += 4
    return score


def workspace_root() -> Path:
    """返回配置/视频所在的工作区根目录（不改变当前目录）。"""
    override = os.environ.get("SCOPE_HOME", "").strip()
    if override:
        p = Path(override).expanduser()
        if p.is_dir():
            return p.resolve()

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        # onedir 的 exe 常比项目根低 3 层（SCOPE\SCOPE_App\dist_onedir\SCOPE_App），
        # 所以必须搜到第 3 层；再按完整度选，避免被 exe 旁的空默认配置挡住。
        candidates = [exe_dir, exe_dir.parent, exe_dir.parent.parent,
                      exe_dir.parent.parent.parent]
        best: Path | None = None
        best_score = -1
        for candidate in candidates:
            score = _workspace_score(candidate)
            if candidate == exe_dir and score >= 4:
                # exe 旁边已有真实配置（roi.json 或标定有 ROI），优先用它；
                # 只有 exe 旁是自动生成的空配置时，才继续向上找项目根。
                return candidate.resolve()
            if score > best_score:
                best, best_score = candidate, score
        if best is not None:
            return best.resolve()
        cwd = Path.cwd()
        if _looks_like_workspace(cwd):
            return cwd.resolve()
        return exe_dir

    here = Path(__file__).resolve()
    for parent in here.parents:
        if _looks_like_workspace(parent):
            return parent.resolve()
    for parent in here.parents:                 # 配置还没生成时按源码布局判断
        if (parent / "scope").is_dir() and (parent / "main.py").is_file():
            return parent.resolve()
    return Path.cwd().resolve()


def prepare() -> Path:
    """切到工作区根目录，并确保它能被 import；返回根目录。"""
    root = workspace_root()
    try:
        os.chdir(root)
    except OSError:
        pass
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def log_exception(app_name: str, exc_type, exc, tb) -> str:
    """把异常写到 ``<root>/logs/<app>_crash_<时间>.log``；返回格式化文本。"""
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    try:
        log_dir = workspace_root() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        (log_dir / f"{app_name}_crash_{stamp}.log").write_text(
            f"{datetime.now():%Y-%m-%d %H:%M:%S}  {app_name}\n\n{text}",
            encoding="utf-8")
    except OSError:
        pass
    stream = getattr(sys, "__stderr__", None)
    if stream is not None:
        try:
            stream.write(text)
        except Exception:                       # 无控制台的 windowed exe
            pass
    return text


def install_crash_handler(app_name: str):
    """安装全局异常钩子：windowed exe 没有控制台，至少留下崩溃日志。"""
    def _hook(exc_type, exc, tb):
        log_exception(app_name, exc_type, exc, tb)

    sys.excepthook = _hook
    return _hook

#!/usr/bin/env python
"""构建 SCOPE_App：编译检查 + PyInstaller 打包成 exe。

默认一步到位，产物为 ``SCOPE_App/dist/SCOPE_App.exe``（单文件、无控制台）。
每次构建都会重新编译检查并重新打包，因此不存在"只改了源码、exe 还是旧的"。

用法::

    python build.py                 # 单文件 exe（推荐分发）
    python build.py --onedir        # 目录版（启动更快，便于看依赖）
    python build.py --console       # 保留控制台，排查启动问题
    python build.py --no-clean      # 复用 build/ 缓存，构建更快
    python build.py --skip-compile  # 跳过 compileall
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent
NAME = "SCOPE_App"
ENTRY = PROJECT / "app_main.py"
ICON = PROJECT / "app" / "assets" / "scope.ico"
VERSION_FILE = PROJECT / "app" / "assets" / "version_info.txt"
SRC_DIRS = [ROOT / "scope", PROJECT / "app"]


def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}TB"


def remove_dir(path: Path) -> None:
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
    except OSError as exc:
        raise SystemExit(
            f"无法清理 {path}：{exc}\n"
            f"如果 exe 正在运行，请先关闭它再重新构建。")


def run(cmd: list, cwd: Path, env: dict | None = None) -> None:
    print("\n$ " + " ".join(str(part) for part in cmd), flush=True)
    subprocess.run([str(part) for part in cmd], cwd=str(cwd), env=env, check=True)


def patch_pyinstaller_dis() -> None:
    """绕开 Python 3.10.0 的 dis 越界缺陷（Pillow 12 的 PIL/Image.py 会触发）。

    PyInstaller 扫描模块字节码时调用 ``dis.get_instructions``，该版本解释器
    在解析个别 EXTENDED_ARG 常量时索引越界；把非法常量按 None 处理即可。
    补丁只在构建进程内生效，不影响打包后的程序。
    """
    import dis

    original = getattr(dis, "_get_const_info", None)
    if original is None or getattr(original, "_scope_safe", False):
        return

    def _safe(arg, const_list):
        try:
            return original(arg, const_list)
        except IndexError:
            return None, f"<bad const {arg}>"

    _safe._scope_safe = True
    dis._get_const_info = _safe


def av_args() -> list:
    """音频门控用 PyAV；装了才收集 FFmpeg 二进制，没装则 exe 自动回退视觉。"""
    try:
        import av  # noqa: F401
    except Exception:
        return []
    return ["--collect-all", "av"]


def main() -> int:
    ap = argparse.ArgumentParser(description="构建 SCOPE_App.exe")
    ap.add_argument("--onedir", action="store_true", help="输出目录版而不是单文件")
    ap.add_argument("--console", action="store_true", help="保留控制台窗口")
    ap.add_argument("--no-clean", action="store_true", help="保留 build/dist，复用缓存")
    ap.add_argument("--skip-compile", action="store_true", help="跳过 compileall 检查")
    ap.add_argument("--dist", default=None,
                    help="输出目录（默认 SCOPE_App/dist；exe 正在运行时可用 dist_new）")
    args = ap.parse_args()
    dist_dir = (Path(args.dist).resolve() if args.dist
                else (PROJECT / "dist").resolve())

    if sys.version_info < (3, 8):
        print("需要 Python 3.8+（推荐 3.10）")
        return 2
    patch_pyinstaller_dis()
    try:
        import PyInstaller  # noqa: F401
        from PyInstaller.__main__ import run as pyi_run
    except ImportError:
        print("缺少 PyInstaller：python -m pip install pyinstaller")
        return 2

    if not ENTRY.exists():
        print(f"找不到入口 {ENTRY}")
        return 2

    if not args.no_clean:
        remove_dir(PROJECT / "build")
        remove_dir(dist_dir)
    (PROJECT / "build").mkdir(parents=True, exist_ok=True)
    dist_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_compile:
        print("\n=== 1/3 编译检查 ===")
        run([sys.executable, "-m", "compileall", "-q"] + SRC_DIRS + [ENTRY], cwd=ROOT)
        print("编译检查通过")

    print("\n=== 2/3 PyInstaller 打包 ===")
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    cmd = [
        "--noconfirm", "--clean",
        "--name", NAME,
        "--distpath", str(dist_dir),
        "--workpath", str(PROJECT / "build"),
        "--specpath", str(PROJECT / "build"),
        "--paths", str(ROOT),
        "--paths", str(PROJECT),
        "--collect-submodules", "scope",
        "--hidden-import", "scope.runtime",
        # 相机实时预览对话框（station.py 内延迟 import，显式收进包）
        "--hidden-import", "app.dialogs.camera_preview",
        # 配置台分页的 CJK 文字渲染走 PIL（cjktext 里是函数内延迟 import）
        "--hidden-import", "PIL.Image",
        "--hidden-import", "PIL.ImageDraw",
        "--hidden-import", "PIL.ImageFont",
        # 追溯页内嵌录像播放（缺失时界面会退回“打开文件”，不影响检测）
        "--hidden-import", "PySide6.QtMultimedia",
        "--hidden-import", "PySide6.QtMultimediaWidgets",
        *av_args(),
        "--log-level", "WARN",
        "--console" if args.console else "--windowed",
    ]
    if ICON.exists():
        cmd += [
            "--icon", str(ICON),
            # 运行期窗口图标：onefile 解包到 _MEIPASS/app/assets
            "--add-data", f"{ICON.parent}{os.pathsep}app/assets",
        ]
    # 海康 MVS Python 封装兜底：优先用本机安装的 MVS，没装 Development 时
    # 用程序自带的 scope/vendor/MvImport（运行时 DLL 仍需本机 MVS Runtime）。
    mvimport = ROOT / "scope" / "vendor" / "MvImport"
    if mvimport.exists():
        cmd += ["--add-data", f"{mvimport}{os.pathsep}scope/vendor/MvImport"]
    if VERSION_FILE.exists():
        cmd += ["--version-file", str(VERSION_FILE)]
    if not args.onedir:
        cmd.append("--onefile")
    cmd.append(str(ENTRY))

    started = time.time()
    try:
        pyi_run(pyi_args=cmd)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if code:
            print(f"\nPyInstaller 退出码：{code}")
            return code

    print("\n=== 3/3 检查产物 ===")
    candidates = [dist_dir / f"{NAME}.exe",
                  dist_dir / NAME / f"{NAME}.exe"]
    exe = next((p for p in candidates if p.exists()), None)
    if exe is None:
        print("构建结束但没有找到 exe，请查看上面的 PyInstaller 输出。")
        return 1
    print(f"OK  {exe}")
    print(f"    大小 {human(exe.stat().st_size)} · 用时 {time.time() - started:.0f}s")
    print(f"    启动：{exe}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

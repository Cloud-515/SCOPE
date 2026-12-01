"""图形界面入口：``python -m app`` 或 ``python main.py --ui``。

命令行参数与 ``main.py`` 的命令行模式保持一致的习惯：
默认自动开始检测，可用 ``--no-autostart`` 打开界面后手动开始；
``--station/--recipe`` 指定启动时使用的配置。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def project_root() -> Path:
    """工作区根目录：源码运行取仓库根，exe 运行取 exe 附近含 config 的目录。"""
    here = Path(__file__).resolve()
    if not getattr(sys, "frozen", False):
        repo = here.parent.parent.parent          # SCOPE_App/app/__main__.py -> SCOPE
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
    from scope.runtime import prepare
    return prepare()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m app",
        description="SCOPE 工位规范工序动作识别 · 图形界面（PySide6）",
    )
    p.add_argument("--station", default=None, help="启动使用的工位 id（默认第一个）")
    p.add_argument("--recipe", default=None, help="启动使用的配方 id（默认工位绑定的）")
    p.add_argument("--autostart", action="store_true",
                   help="启动即开始检测（默认不检测，由使用者选好视频源后点「开始检测」）")
    p.add_argument("--no-autostart", action="store_true",
                   help="强制不自动检测（覆盖配置里的 live.auto_start）")
    p.add_argument("--config-dir", default=None, help="配置目录（默认 <项目根>/config）")
    p.add_argument("--quit-after", type=float, default=None,
                   help="N 秒后自动退出（自检用）")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    root = project_root()                  # 会切到工作区根目录（config/视频就在这里）

    try:
        from PySide6.QtGui import QFont, QIcon
        from PySide6.QtWidgets import QApplication
    except ImportError:
        sys.stderr.write(
            "\n[SCOPE] 图形界面需要 PySide6：\n"
            "        python -m pip install PySide6\n"
            "        安装后可用 python -m app 启动，或继续用命令行模式 python main.py\n\n")
        return 2

    from . import theme
    from .icon import icon_path
    from .main_window import MainWindow
    from scope.config import ConfigStore
    from scope.version import __version__

    app = QApplication(sys.argv[:1])
    app.setApplicationName("SCOPE")
    app.setApplicationDisplayName("SCOPE")
    app.setOrganizationName("SCOPE")
    app.setApplicationVersion(__version__)
    icon = icon_path()
    if icon:
        app.setWindowIcon(QIcon(icon))
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 9))
    app.setStyleSheet(theme.stylesheet())

    config_dir = Path(args.config_dir) if args.config_dir else (root / "config")
    store = ConfigStore(config_dir)
    created = store.ensure_defaults(legacy_roi=config_dir / "roi.json")
    if created:
        print("已生成默认配置：")
        for path in created:
            print("   ", path)
        if not (config_dir / "roi.json").is_file():
            print("警告：默认配置的标定没有 ROI，检测无法运行。")
            print("      请用 SCOPE_HOME 指向已有工作区，或先在配置台完成标定。")

    app_cfg = store.load_app()
    # 默认不自动检测：由使用者选好视频源后点「开始检测」。
    # 无人值守场景可把配置里的 live.auto_start 设为 true，或用 --autostart 启动。
    autostart = bool((app_cfg.get("live") or {}).get("auto_start", False))
    if args.autostart:
        autostart = True
    if args.no_autostart:
        autostart = False
    window = MainWindow(store, app_cfg, autostart=autostart)
    if args.station:
        window.apply_config(args.station, args.recipe, start=autostart,
                            persist_binding=False)
    window.show()

    if args.quit_after:
        from PySide6.QtCore import QTimer
        QTimer.singleShot(int(args.quit_after * 1000), window.close)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""SCOPE 主程序 GUI 入口。

源码运行::

    python SCOPE_App/app_main.py
    python -m app                    # 在 SCOPE_App 目录下

打包成 ``SCOPE_App.exe`` 后行为一致：``scope.runtime`` 会定位到含
``config/`` 的工作区根目录，配置、视频、模型都用同一套相对路径。
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent


def main(argv=None) -> int:
    if not getattr(sys, "frozen", False):
        for path in (PROJECT, ROOT):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))

    from scope.runtime import install_crash_handler
    install_crash_handler("SCOPE_App")

    from app.__main__ import main as app_main
    return app_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())

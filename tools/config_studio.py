#!/usr/bin/env python
"""兼容旧入口：配置台已迁到 ``SCOPE_Studio/``。

保留这个文件是为了让以前的快捷方式 / 文档命令继续能用：

    python tools/config_studio.py

新入口（推荐）::

    python SCOPE_Studio/studio_main.py
    python SCOPE_Studio/build.py          # 打包成 exe
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.path.join(ROOT, "SCOPE_Studio")
for path in (PROJECT, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from studio import main  # noqa: E402


if __name__ == "__main__":
    main()

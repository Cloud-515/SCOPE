# -*- coding: utf-8 -*-
"""量 exe 启动到退出的耗时（--quit-after 自检）；超时则结束进程。"""
from __future__ import annotations

import os
import subprocess
import time

ROOT = r"E:\c#code\SCOPE"
EXE = os.path.join(ROOT, "SCOPE_App", "dist", "SCOPE_App.exe")

env = dict(os.environ)
env["QT_QPA_PLATFORM"] = "offscreen"
t0 = time.perf_counter()
p = subprocess.Popen([EXE, "--autostart", "--quit-after", "10"],
                     cwd=ROOT, env=env,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
waited = None
try:
    out, _ = p.communicate(timeout=75)
    waited = time.perf_counter() - t0
    print("退出码", p.returncode, "耗时 %.1fs" % waited)
    txt = out.decode("utf-8", "replace").strip()
    print("输出:", txt[:800] if txt else "(无)")
except subprocess.TimeoutExpired:
    print("75s 未退出 -> 强制结束")
    p.kill()
    out, _ = p.communicate()
    print("输出:", out.decode("utf-8", "replace")[:800])

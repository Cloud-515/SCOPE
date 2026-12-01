"""检查打包进 exe 的 scope.detectors 是否是新版（含 settle_frames/shadow 判据）。"""
import marshal
import sys

from PyInstaller.archive.readers import ZlibArchiveReader

path = sys.argv[1] if len(sys.argv) > 1 else "SCOPE_App/build/SCOPE_App/PYZ-00.pyz"
z = ZlibArchiveReader(path)
name = "scope.detectors"
print("in archive:", name in z.toc)
data = z.extract(name)
if isinstance(data, tuple):
    data = data[0]
code = data if hasattr(data, "co_consts") else marshal.loads(data)
found = set()


def walk(co):
    for c in co.co_consts:
        if hasattr(c, "co_consts"):
            walk(c)
        elif isinstance(c, str):
            found.add(c)


walk(code)
keys = ["settle_frames", "confirm", "screw_shadow_frac", "bright_delta",
        "search_expand", "有螺丝", "已拆", "profile" ]
for k in keys:
    print(f"  {k!r}: {k in found}")
print("total strings:", len(found))

"""检查打包进 Studio 的 schema 是否含新参数规格。"""
import marshal
import sys

from PyInstaller.archive.readers import ZlibArchiveReader

path = sys.argv[1] if len(sys.argv) > 1 else "SCOPE_Studio/build/SCOPE_Studio/PYZ-00.pyz"
z = ZlibArchiveReader(path)
for name in ("scope.detectors", "scope.config.schema"):
    if name not in z.toc:
        print(name, "MISSING")
        continue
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
    print(name, "contains:",
          {k: (k in found) for k in
           ("settle_frames", "screw_shadow_frac", "bright_delta",
            "亮核高于垫片的亮度差", "头部投影占比")})

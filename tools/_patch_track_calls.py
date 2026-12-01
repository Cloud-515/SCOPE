import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
paths = [
    r"tools\_check_full_chain.py",
    r"tools\_test_engine_ab.py",
    r"tools\_check_s1_unlock.py",
    r"tools\_check_full_chain_progress_gate.py",
    r"tools\_check_weld_unlock_time.py",
    r"tools\_check_weld_active0.py",
    r"tools\_diag_weld_geom.py",
    r"tools\_diag_weld_rows.py",
    r"tools\_diag_s1_presence.py",
]
for rel in paths:
    p = os.path.join(ROOT, rel)
    s = open(p, encoding="utf-8").read()
    if "ep.track(frame)" in s:
        print("already", rel)
        continue
    n = s
    n = n.replace("        det = ep.detect(frame, idx / fps)",
                  "        ep.track(frame)\n        det = ep.detect(frame, idx / fps)")
    n = n.replace("        det = ep.detect(frame, t)",
                  "        ep.track(frame)\n        det = ep.detect(frame, t)")
    n = n.replace("        det = ep.detect(fr, target)",
                  "        ep.track(fr)\n        det = ep.detect(fr, target)")
    if n == s:
        print("NO MATCH", rel)
        continue
    open(p, "w", encoding="utf-8").write(n)
    print("patched", rel)

import io

p = "scope/detectors.py"
s = io.open(p, encoding="utf-8").read()
s = s.replace("verify_s: float = 0.8, evid_min: float = 0.002,",
              "verify_s: float = 0.6, evid_min: float = 0.0015,")
s = s.replace("unmark_on_loss: int = 1, require_contact: int = 1,",
              "unmark_on_loss: int = 0, require_contact: int = 1,")
s = s.replace("persist_frames: int = 5, quiet_s: float = 0.4,",
              "persist_frames: int = 5, quiet_s: float = 0.25,")
s = s.replace("persist_frames: int = 6, quiet_s: float = 0.4,",
              "persist_frames: int = 5, quiet_s: float = 0.25,")
io.open(p, "w", encoding="utf-8", newline="\n").write(s)

p = "scope/config/schema.py"
s = io.open(p, encoding="utf-8").read()
s = s.replace('"key": "verify_s", "label": "接触后验证时长", "kind": "float", "default": 0.8,',
              '"key": "verify_s", "label": "接触后验证时长", "kind": "float", "default": 0.6,')
s = s.replace('"key": "quiet_s", "label": "接触后静默时长", "kind": "float", "default": 0.4,',
              '"key": "quiet_s", "label": "接触后静默时长", "kind": "float", "default": 0.25,')
s = s.replace('"key": "persist_frames", "label": "持续帧数", "kind": "int", "default": 6,',
              '"key": "persist_frames", "label": "持续帧数", "kind": "int", "default": 5,')
s = s.replace('"key": "evid_min", "label": "线证据占比下限", "kind": "float", "default": 0.002,',
              '"key": "evid_min", "label": "线证据占比下限", "kind": "float", "default": 0.0015,')
s = s.replace('"key": "unmark_on_loss", "label": "线消失可撤销", "kind": "int", "default": 1,',
              '"key": "unmark_on_loss", "label": "线消失可撤销", "kind": "int", "default": 0,')
io.open(p, "w", encoding="utf-8", newline="\n").write(s)

p = "config/recipes/RP01.json"
s = io.open(p, encoding="utf-8").read()
s = s.replace('"verify_s": 0.8,', '"verify_s": 0.6,')
s = s.replace('"quiet_s": 0.4,', '"quiet_s": 0.25,')
s = s.replace('"persist_frames": 6,', '"persist_frames": 5,')
s = s.replace('"evid_min": 0.002,', '"evid_min": 0.0015,')
s = s.replace('"unmark_on_loss": 1,', '"unmark_on_loss": 0,')
s = s.replace('"min_marked_ratio": 0.88,', '"min_marked_ratio": 0.86,')
s = s.replace('"need": 0.88', '"need": 0.86')
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")

"""修正合成测试的变换方向后重跑。"""
import io
import subprocess
import sys

p = "tools/test_anchor_unit.py"
s = io.open(p, encoding="utf-8").read()
old = """        cur = cv2.warpAffine(scene, cv2.invertAffineTransform(fwd), (scene.shape[1], scene.shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(180, 180, 180))"""
new = """        # cv2.warpAffine 未设 WARP_INVERSE_MAP 时，传入矩阵是『源->目标』正向变换
        # （内部自行求逆）。实测：M=[[2,0,0],[0,2,0]] 把内容放大 2 倍。
        cur = cv2.warpAffine(scene, fwd, (scene.shape[1], scene.shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(180, 180, 180))"""
if old in s:
    s = s.replace(old, new)
    io.open(p, "w", encoding="utf-8").write(s)
    print("已修正测试方向")
else:
    print("目标串未找到（可能已修）")

r = subprocess.run([sys.executable, p], capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
print(r.stdout)
print("STDERR:", r.stderr[-500:] if r.stderr else "无")

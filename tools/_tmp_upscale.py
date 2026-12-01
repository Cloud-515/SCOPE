from PIL import Image
import glob, os

os.makedirs('out/screw_ref', exist_ok=True)
for f in glob.glob('视频内拧螺丝参考/*.png'):
    im = Image.open(f).convert('RGB')
    scale = max(1, int(480 / max(im.width, im.height)))
    im2 = im.resize((im.width * scale, im.height * scale), Image.LANCZOS)
    out = os.path.join('out/screw_ref', os.path.basename(f))
    im2.save(out)
    print(out, im.size, '->', im2.size)

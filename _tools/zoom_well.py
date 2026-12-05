import os
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img = Image.open(os.path.join(ROOT, "Разрез_1.jpg")).convert("RGB")
d = os.path.join(ROOT, "_tools", "crops", "zoom")
os.makedirs(d, exist_ok=True)
for name, box, sc in [
    ("well7321_mid", (1470, 780, 1560, 1060), 5),
    ("well7351_mid", (990, 700, 1080, 1000), 5),
]:
    c = img.crop(box)
    c = c.resize((c.width * sc, c.height * sc), Image.NEAREST)
    c.save(os.path.join(d, name + ".png"))
    print(name, c.size)

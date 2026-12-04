import os, glob
from PIL import Image

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img_path = glob.glob(os.path.join(root, '*.jpg'))[0]
im = Image.open(img_path)
print(im.size, im.mode)
W, H = im.size

crops = {
    'crop_A_7321_7350': (1150, 300, 2500, 1450),
    'crop_B_7322_7323': (2150, 250, 3400, 1450),
    'crop_C_7320_7351': (400, 300, 1400, 1500),
    'crop_D_ore_text': (1300, 1450, 2900, 1720),
    'crop_E_legend_stamp': (3600, 1400, 4859, 2100),
    'crop_F_scalebar': (400, 1400, 1500, 1800),
}
d = os.path.join(root, '_tools', 'crops')
os.makedirs(d, exist_ok=True)
for name, box in crops.items():
    c = im.crop(box)
    # upscale x2 for small crops to keep numbers legible
    c.save(os.path.join(d, name + '.png'))
    print(name, c.size)

import os, glob
from PIL import Image
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
im = Image.open(glob.glob(os.path.join(root, '*.jpg'))[0])
d = os.path.join(root, '_tools', 'crops')
# strip around well 7321 (x~1509) full height
for name, box in {
    'strip_7321': (1420, 320, 1620, 1290),
    'strip_7320': (560, 420, 720, 1300),
}.items():
    c = im.crop(box)
    c = c.resize((c.width*2, c.height*2), Image.LANCZOS)
    c.save(os.path.join(d, name + '.png'))
    print(name, c.size)

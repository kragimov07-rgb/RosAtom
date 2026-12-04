import os, glob, numpy as np
from PIL import Image
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
im = Image.open(glob.glob(os.path.join(root, '*.jpg'))[0]).convert('RGB')
a = np.asarray(im).astype(np.int32)
lum = (a[:,:,0]*299 + a[:,:,1]*587 + a[:,:,2]*114)//1000
dark = lum < 128
for y in range(2020, 2075):
    row = dark[y, 3500:4300]
    xs = np.where(row)[0]
    if len(xs) < 20: continue
    runs = []
    s = xs[0]; p = xs[0]
    for x in xs[1:]:
        if x - p > 2:
            runs.append((s+3500, p+3500)); s = x
        p = x
    runs.append((s+3500, p+3500))
    print(y, [r for r in runs if r[1]-r[0] >= 2])

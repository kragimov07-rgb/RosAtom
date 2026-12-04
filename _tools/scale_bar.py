import os, glob, numpy as np
from PIL import Image
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
im = Image.open(glob.glob(os.path.join(root, '*.jpg'))[0]).convert('RGB')
a = np.asarray(im).astype(np.int32)
H, W, _ = a.shape
lum = (a[:,:,0]*299 + a[:,:,1]*587 + a[:,:,2]*114)//1000
dark = lum < 128

# scan rows in the stamp area for the longest horizontal dark run in x 3500..4200
best = None
for y in range(1950, 2120):
    row = dark[y, 3500:4200]
    xs = np.where(row)[0]
    if len(xs) < 100: continue
    # contiguous runs
    runs = []
    s = xs[0]; p = xs[0]
    for x in xs[1:]:
        if x - p > 3:
            runs.append((s+3500, p+3500)); s = x
        p = x
    runs.append((s+3500, p+3500))
    for r in runs:
        ln = r[1]-r[0]
        if best is None or ln > best[0]:
            best = (ln, y, r)
print('longest horizontal dark run near scale bar:', best)
print('=> px per 50 m unknown; need tick positions')

# Also measure: elevation reference line "Гор.1100" - long light gray horizontal line near y 850-900
for y in range(840, 920):
    row = lum[y, 100:1400]
    cnt = (row < 200).sum()
    if cnt > 300:
        xs = np.where(row < 200)[0]
        print('candidate reference line y=', y, 'count', cnt, 'x', xs.min()+100, xs.max()+100)

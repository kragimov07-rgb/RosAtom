import os, glob, numpy as np
from PIL import Image

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img_path = glob.glob(os.path.join(root, '*.jpg'))[0]
im = Image.open(img_path).convert('RGB')
a = np.asarray(im).astype(np.int16)
H, W, _ = a.shape
R, G, B = a[:,:,0], a[:,:,1], a[:,:,2]
dark = (R < 150) & (G < 150) & (B < 150)

def longest_run(col_bool):
    best = (0, 0, 0)
    s = None
    for i, v in enumerate(col_bool):
        if v and s is None: s = i
        elif not v and s is not None:
            if i - s > best[0]: best = (i - s, s, i - 1)
            s = None
    if s is not None and len(col_bool) - s > best[0]:
        best = (len(col_bool) - s, s, len(col_bool) - 1)
    return best

cands = []
for x in range(70, W-70):
    ln, y0, y1 = longest_run(dark[300:1400, x])
    if ln > 300:
        cands.append((x, ln, y0+300, y1+300))
print('columns with long vertical dark runs:', len(cands))
# group contiguous columns
groups = []
if cands:
    cur = [cands[0]]
    for c in cands[1:]:
        if c[0] - cur[-1][0] <= 3: cur.append(c)
        else: groups.append(cur); cur = [c]
    groups.append(cur)
print('groups:', len(groups))
for g in groups:
    best = max(g, key=lambda t: t[1])
    print(f'  x {g[0][0]}-{g[-1][0]}  best x={best[0]} len={best[1]} y {best[2]}..{best[3]}')

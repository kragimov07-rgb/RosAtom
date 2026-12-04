import os, glob, numpy as np
from PIL import Image

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img_path = glob.glob(os.path.join(root, '*.jpg'))[0]
im = Image.open(img_path).convert('RGB')
a = np.asarray(im).astype(np.int16)
H, W, _ = a.shape
ai = a.astype(np.int32)
lum = (ai[:,:,0]*299 + ai[:,:,1]*587 + ai[:,:,2]*114)//1000
dark = lum < 200

y0, y1 = 300, 1420
sub = dark[y0:y1, :]
colcount = sub.sum(axis=0)
print('max col count', colcount.max())
thr = 380
cand = np.where(colcount > thr)[0]
groups = []
if len(cand):
    cur = [cand[0]]
    for c in cand[1:]:
        if c - cur[-1] <= 4: cur.append(c)
        else: groups.append(cur); cur = [c]
    groups.append(cur)
print('groups:', len(groups))
trunks = []
for g in groups:
    seg = colcount[g[0]:g[-1]+1]
    x = g[0] + int(np.argmax(seg))
    col = sub[:, x]
    rows = np.where(col)[0]
    # merge with gaps <= 25
    merged = []
    s = rows[0]; p = rows[0]
    for r in rows[1:]:
        if r - p > 25: merged.append((int(s), int(p))); s = r
        p = r
    merged.append((int(s), int(p)))
    best = max(merged, key=lambda t: t[1]-t[0])
    print(f'  x={x:5d} count={int(seg.max()):5d} span y={best[0]+y0}..{best[1]+y0} len={best[1]-best[0]}')
    trunks.append((x, best[0]+y0, best[1]+y0))

marks = [1145.50, 1149.50, 1154.60, 1158.70, 1161.90, 1167.80]
depths = [89.5, 104.4, 101.1, 103.7, 100.1, 85.6]
names = [7320, 7351, 7321, 7350, 7322, 7323]
trunks = sorted(trunks)[:6]
print(len(trunks), 'trunks')
for i, (x, t, b) in enumerate(trunks):
    if i < len(names):
        print(f'{names[i]}: x={x} top={t} bottom={b} len={b-t}')
if len(trunks) == 6:
    Y = np.array([t[1] for t in trunks], float)
    M = np.array(marks, float)
    A = np.vstack([Y, np.ones_like(Y)]).T
    b_, a_ = np.linalg.lstsq(A, M, rcond=None)[0]
    print(f'\nfit: mark = {a_:.3f} + {b_:.6f}*y   px/m={1/abs(b_):.2f}')
    for (x, t, bb), m, d in zip(trunks, marks, depths):
        pred = a_ + b_*t
        mk_bot = a_ + b_*bb
        print(f'  resid_top={m-pred:+6.2f}   depth_from_px={m-mk_bot:7.2f} label={d:6.2f} diff={m-mk_bot-d:+6.2f} ({100*(m-mk_bot-d)/d:+5.1f}%)')

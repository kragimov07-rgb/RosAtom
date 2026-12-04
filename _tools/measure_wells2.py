import os, glob, numpy as np
from PIL import Image

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img_path = glob.glob(os.path.join(root, '*.jpg'))[0]
im = Image.open(img_path).convert('RGB')
a = np.asarray(im).astype(np.int16)
H, W, _ = a.shape
R, G, B = a[:,:,0], a[:,:,1], a[:,:,2]
dark = (R < 150) & (G < 150) & (B < 150)
dark = dark[:, 60:W-60]   # drop sheet border
off = 60

band = dark[400:1250, :]
colcount = band.sum(axis=0)
cand = np.where(colcount > 250)[0]
groups = []
if len(cand):
    s = cand[0]; p = cand[0]
    for c in cand[1:]:
        if c - p > 8:
            groups.append((s, p)); s = c
        p = c
    groups.append((s, p))
wells = []
for g in groups:
    seg = colcount[g[0]:g[1]+1]
    x = g[0] + int(np.argmax(seg)) + off
    wells.append(x)
print('trunk x:', wells)

marks = {7320: 1145.50, 7351: 1149.50, 7321: 1154.60, 7350: 1158.70, 7322: 1161.90, 7323: 1167.80}
depths = {7320: 89.5, 7351: 104.4, 7321: 101.1, 7350: 103.7, 7322: 100.1, 7323: 85.6}
order = [7320, 7351, 7321, 7350, 7322, 7323]

tops, bots = {}, {}
for i, x in enumerate(wells[:6]):
    col = dark[:, x-1:x+2].sum(axis=1)
    rows = np.where(col >= 1)[0]
    rows = rows[(rows > 280) & (rows < 1450)]
    runs = []
    if len(rows):
        s = rows[0]; p = rows[0]
        for r in rows[1:]:
            if r - p > 15:
                runs.append((int(s), int(p))); s = r
            p = r
        runs.append((int(s), int(p)))
    runs = [r for r in runs if r[1]-r[0] > 150]
    if runs:
        r = max(runs, key=lambda t: t[1]-t[0])
        tops[order[i]] = r[0]; bots[order[i]] = r[1]
        print(f'{order[i]:5d} x={x:5d} top={r[0]:5d} bot={r[1]:5d} len={r[1]-r[0]:5d}')
    else:
        print(f'{order[i]:5d} x={x:5d} runs={runs}')

Y = np.array([tops[t] for t in order], float)
M = np.array([marks[t] for t in order], float)
b, a0 = np.polyfit(Y, M, 1)
pred = a0 + b*Y
print(f'\nfit: mark = {a0:.3f} + {b:.6f}*y   (px per m = {1/abs(b):.2f})')
for t, p in zip(order, pred):
    print(f'  {t}: y={tops[t]:5d} fit={p:9.2f} label={marks[t]:9.2f} resid={marks[t]-p:+.2f}')

print('\ntrunk bottom vs printed depth:')
for t in order:
    mk = a0 + b*bots[t]
    d = marks[t] - mk
    print(f'  {t}: bot_mark={mk:9.2f} depth={d:7.2f} label={depths[t]:6.2f} diff={d-depths[t]:+6.2f} ({100*(d-depths[t])/depths[t]:+5.1f}%)')

# horizontal scale / position: distances between wells along profile in px
print('\nhorizontal spacing (px):')
for i in range(len(wells)-1):
    print(f'  {order[i]} -> {order[i+1]}: {wells[i+1]-wells[i]} px')

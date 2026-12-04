import os, glob, numpy as np
from PIL import Image

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img_path = glob.glob(os.path.join(root, '*.jpg'))[0]
im = Image.open(img_path).convert('RGB')
a = np.asarray(im).astype(np.int16)
H, W, _ = a.shape
print('size', W, H)
R, G, B = a[:,:,0], a[:,:,1], a[:,:,2]
dark = (R < 90) & (G < 90) & (B < 90)

# 1) find vertical well trunks: column darkness in band y 350..1300
band = dark[350:1300, :]
colcount = band.sum(axis=0)
cand = np.where(colcount > 350)[0]
groups = []
if len(cand):
    start = cand[0]; prev = cand[0]
    for c in cand[1:]:
        if c - prev > 6:
            groups.append((start, prev)); start = c
        prev = c
    groups.append((start, prev))
print('candidate column groups (x ranges, peak count):')
well_x = []
for g in groups:
    seg = colcount[g[0]:g[1]+1]
    x = g[0] + int(np.argmax(seg))
    well_x.append(x)
    print('  x', g[0], '-', g[1], 'best', x, 'count', int(seg.max()))

# 2) vertical extent of each trunk
res = []
for x in well_x:
    col = dark[:, max(0,x-2):x+3].sum(axis=1)
    rows = np.where(col >= 3)[0]
    rows = rows[(rows > 250) & (rows < 1500)]
    if len(rows) == 0: continue
    # contiguous runs
    runs = []
    s = rows[0]; p = rows[0]
    for r in rows[1:]:
        if r - p > 12:
            runs.append((s, p)); s = r
        p = r
    runs.append((s, p))
    runs = [r for r in runs if r[1]-r[0] > 100]
    res.append((x, runs))
    print('x', x, 'runs', runs)

wells = {7320: None, 7351: None, 7321: None, 7350: None, 7322: None, 7323: None}
marks = {7320: 1145.50, 7351: 1149.50, 7321: 1154.60, 7350: 1158.70, 7322: 1161.90, 7323: 1167.80}
depths = {7320: 89.5, 7351: 104.4, 7321: 101.1, 7350: 103.7, 7322: 100.1, 7323: 85.6}
order = [7320, 7351, 7321, 7350, 7322, 7323]
print()
print('well  x    top_y  bot_y  len_px')
tops = {}
bots = {}
for i, (x, runs) in enumerate(res):
    if i >= len(order): break
    if not runs: continue
    r = max(runs, key=lambda t: t[1]-t[0])
    tops[order[i]] = r[0]; bots[order[i]] = r[1]
    print(f'{order[i]}  {x:5d}  {r[0]:5d}  {r[1]:5d}  {r[1]-r[0]:5d}')

# 3) fit mark = a + b*y over wellheads
xs = [t for t in order if t in tops]
Y = np.array([tops[t] for t in xs], float)
M = np.array([marks[t] for t in xs], float)
b, a0 = np.polyfit(Y, M, 1)
print(f'\nfit: mark = {a0:.3f} + {b:.6f} * y   (m per px = {b:.6f})')
for t in xs:
    pred = a0 + b*tops[t]
    print(f'  {t}: y={tops[t]:5d} mark_fit={pred:9.2f} mark_label={marks[t]:9.2f} resid={marks[t]-pred:+.2f}')

print('\nbottom of trunk vs printed depth:')
for t in xs:
    mk_bot = a0 + b*bots[t]
    d_pix = marks[t] - mk_bot
    print(f'  {t}: bot_y={bots[t]:5d} mark={mk_bot:9.2f} depth_px={d_pix:7.2f}  depth_label={depths[t]:7.2f}  diff={d_pix-depths[t]:+.2f}  ({100*(d_pix-depths[t])/depths[t]:+.1f}%)')

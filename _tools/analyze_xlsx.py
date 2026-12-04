import os, glob, openpyxl, io, json

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
xp = glob.glob(os.path.join(root, '*.xlsx'))[0]
wb = openpyxl.load_workbook(xp, data_only=True)
ws = wb.active
hdr = [c.value for c in ws[1]]
rows = []
for r in ws.iter_rows(min_row=2, values_only=True):
    if r[0] is None: continue
    rows.append(r)

well_depth = {7320: 89.5, 7351: 104.4, 7321: 101.1, 7350: 103.7, 7322: 100.1, 7323: 85.6}
out = io.StringIO()
def P(*a): print(*a, file=out)

P('rows:', len(rows))
P('header cols:', len(hdr))
P()
P(f'{"well":>6} {"ustie":>9} {"ugv":>9} {"layers":>6} {"last_bot":>10} {"zaboy_mk":>9} {"gap":>7}')
summary = []
for r in rows:
    n = int(r[0]); u = r[1]; w = r[2]
    bots = []; descs = []
    i = 3
    while i + 1 < len(r) - 2:
        b = r[i]; d = r[i+1]
        if b is not None or d is not None:
            bots.append(b); descs.append(d)
        i += 2
    last = bots[-1] if bots else None
    zab = well_depth.get(n)
    zab_mk = (u - zab) if zab else None
    gap = (last - zab_mk) if last and zab_mk is not None else None
    P(f'{n:6d} {u:9.2f} {w:9.2f} {len(bots):6d} {last:10.2f} {zab_mk:9.2f} {gap:+7.2f}')
    summary.append((n, u, w, bots, descs, gap))

P()
P('--- per-well layer thicknesses (m) ---')
for n, u, w, bots, descs, gap in summary:
    tops = [u] + bots[:-1]
    th = [round(a - b, 2) for a, b in zip(tops, bots)]
    P(f'{n}: {th}')
    P(f'    zgv={round(u-w,2)} m; sum thickness={round(sum(th),2)}; zaboy={well_depth[n]}')

P()
P('--- lithology classes ---')
from collections import Counter
cnt = Counter()
for n, u, w, bots, descs, gap in summary:
    for d in descs:
        cnt[d] += 1
for k, v in cnt.most_common():
    P(f'{v:3d}  {k}')
P('total classes:', len(cnt))
P('total layers:', sum(len(b) for _, _, _, b, _, _ in summary))

P()
P('--- checks ---')
for n, u, w, bots, descs, gap in summary:
    mono = all(bots[i] > bots[i+1] for i in range(len(bots)-1))
    below_ugv = [b for b in bots if b > w]
    P(f'{n}: strictly decreasing={mono}; boundaries above water level={len(below_ugv)}')
    for i, (b, d) in enumerate(zip(bots, descs)):
        if b is None or d is None:
            P(f'   !! incomplete pair at layer {i+1}: bot={b} desc={d}')

P()
P('--- ore cells ---')
for r in rows:
    P(f'{int(r[0])}: AN={r[-2]} AO={r[-1]}')

open(os.path.join(root, '_tools', 'xlsx_analysis.txt'), 'w', encoding='utf-8').write(out.getvalue())
print('ok')

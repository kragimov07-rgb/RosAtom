import re, os, glob, io
import numpy as np
from PIL import Image

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = [x for x in glob.glob(os.path.join(root, '*.pdf')) if os.path.getsize(x) > 50_000_000][0]
data = open(p, 'rb').read()
objs = {}
for m in re.finditer(rb'(\d+)\s+(\d+)\s+obj\b', data):
    num = int(m.group(1)); start = m.end()
    e = data.find(b'endobj', start)
    if e < 0: continue
    body = data[start:e]
    si = body.find(b'stream')
    if si >= 0:
        dic = body[:si]; s = si + 6
        if body[s:s+2] == b'\r\n': s += 2
        elif body[s:s+1] in (b'\n', b'\r'): s += 1
        e2 = body.rfind(b'endstream')
        objs[num] = (dic, body[s:e2] if e2 > 0 else body[s:])
    else:
        objs[num] = (body, None)
def getref(dic, key):
    m = re.search(key.encode() + rb'\s+(\d+)\s+0\s+R', dic)
    return int(m.group(1)) if m else None
rm = re.search(rb'/Root\s+(\d+)\s+0\s+R', data)
rdic = objs[int(rm.group(1))][0]
pages = []
def walk(num, d=0):
    if d > 10 or num not in objs: return
    dic = objs[num][0]
    kids = re.search(rb'/Kids\s*\[(.*?)\]', dic, re.S)
    if kids:
        for k in re.finditer(rb'(\d+)\s+0\s+R', kids.group(1)):
            walk(int(k.group(1)), d+1)
    else:
        pages.append(num)
walk(getref(rdic, '/Pages'))
def page_image(pnum):
    dic = objs[pnum][0]
    res = dic
    r = getref(dic, '/Resources')
    if r: res = objs[r][0]
    m = re.search(rb'/XObject\s*<<(.*?)>>', res, re.S)
    txt = m.group(1) if m else b''
    refs = re.findall(rb'/([A-Za-z0-9#_.+-]+)\s+(\d+)\s+0\s+R', txt)
    best = None
    for name, num in refs:
        num = int(num)
        if num in objs and re.search(rb'/Subtype\s*/Image', objs[num][0]):
            wm = re.search(rb'/Width\s+(\d+)', objs[num][0])
            hm = re.search(rb'/Height\s+(\d+)', objs[num][0])
            if wm and hm:
                area = int(wm.group(1)) * int(hm.group(1))
                if best is None or area > best[0]:
                    best = (area, num)
    return best[1] if best else None

rows = []
for i, pnum in enumerate(pages, 1):
    inum = page_image(pnum)
    dic, raw = objs[inum]
    w = int(re.search(rb'/Width\s+(\d+)', dic).group(1))
    h = int(re.search(rb'/Height\s+(\d+)', dic).group(1))
    im = Image.open(io.BytesIO(raw)); im.draft('RGB', (500, 500)); im = im.convert('RGB')
    a = np.asarray(im).astype(np.int16)
    R, G, B = a[:,:,0], a[:,:,1], a[:,:,2]
    mx = np.maximum(np.maximum(R, G), B); mn = np.minimum(np.minimum(R, G), B)
    sat = (mx - mn) > 40                      # colored ink
    coloured_frac = float(sat.mean())
    # strong green / red
    green = ((G > R + 30) & (G > B + 10)).mean()
    red = ((R > G + 40) & (R > B + 40)).mean()
    dark = (mx < 140).mean()
    rows.append((i, w, h, round(coloured_frac*100, 2), round(float(green)*100, 2), round(float(red)*100, 2), round(float(dark)*100, 2)))

print('page  WxH              colour%  green%  red%   dark%')
for r in rows:
    print('p%-3d %5dx%-5d %7.2f %7.2f %6.2f %6.2f' % r)
low = [r[0] for r in rows if r[3] < 1.0]
print('\nlow-colour pages (likely legend/text):', low)

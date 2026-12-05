import re, os, glob, io, sys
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

d = os.path.join(root, '_tools', 'crops', 'dataset')
os.makedirs(d, exist_ok=True)

want = [1, 4, 6, 7, 9, 28, 34, 56]
for i in want:
    inum = page_image(pages[i-1])
    dic, raw = objs[inum]
    im = Image.open(io.BytesIO(raw)); im.draft('RGB', (2400, 2400)); im = im.convert('RGB')
    print('p%d' % i, im.size)
    im.save(os.path.join(d, 'p%02d.png' % i))
    # full-res crops of corners for text quality
    if i in (1, 9):
        im2 = Image.open(io.BytesIO(raw))
        im2 = im2.convert('RGB')
        W, H = im2.size
        c1 = im2.crop((0, 0, min(1400, W), min(900, H)))
        c1 = c1.resize((c1.width, c1.height))
        c1.save(os.path.join(d, 'p%02d_topleft.png' % i))
        c2 = im2.crop((max(0, W-1400), max(0, H-900), W, H))
        c2.save(os.path.join(d, 'p%02d_bottomright.png' % i))
print('done')

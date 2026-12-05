import re, os, glob, io, zlib
import numpy as np
from PIL import Image, ImageDraw, ImageOps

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
    if not txt:
        xr = getref(res, '/XObject')
        if xr: txt = objs[xr][0]
    refs = re.findall(rb'/([A-Za-z0-9#_.+-]+)\s+(\d+)\s+0\s+R', txt)
    if not refs:
        return None
    # pick the largest image object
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

info, thumbs = [], []
for i, pnum in enumerate(pages, 1):
    inum = page_image(pnum)
    if inum is None:
        info.append((i, 0, 0, 0)); thumbs.append(None); continue
    dic, raw = objs[inum]
    w = int(re.search(rb'/Width\s+(\d+)', dic).group(1))
    h = int(re.search(rb'/Height\s+(\d+)', dic).group(1))
    info.append((i, w, h, len(raw)))
    try:
        im = Image.open(io.BytesIO(raw))
        im.draft('RGB', (400, 400))
        im = im.convert('RGB')
        thumbs.append(im)
    except Exception as e:
        thumbs.append(None)
        print('err page', i, e)

print('pages with thumbs:', sum(1 for t in thumbs if t))
for rec in info:
    print(' p%-3d %5sx%-5s %6.1f MB' % (rec[0], rec[1], rec[2], rec[3]/1e6))

# check inversion: sample brightness
for i, t in enumerate(thumbs):
    if t is not None:
        arr = np.asarray(t.convert('L'))
        print('page', i+1, 'mean brightness', round(float(arr.mean()), 1))
        break

COLS, CELL = 7, 360
rows = (len(thumbs) + COLS - 1) // COLS
sheet = Image.new('RGB', (COLS*CELL, rows*CELL), 'white')
dr = ImageDraw.Draw(sheet)
for idx, t in enumerate(thumbs):
    cx, cy = (idx % COLS)*CELL, (idx // COLS)*CELL
    if t is not None:
        r = min((CELL-20)/t.width, (CELL-20)/t.height)
        tt = t.resize((max(1, int(t.width*r)), max(1, int(t.height*r))), Image.LANCZOS)
        sheet.paste(tt, (cx+10, cy+10))
    dr.rectangle([cx, cy, cx+CELL-1, cy+CELL-1], outline=(170,170,170))
    dr.text((cx+8, cy+CELL-16), 'p%d' % (idx+1), fill=(200,0,0))
outp = os.path.join(root, '_tools', 'crops', 'dataset_contact_sheet.png')
sheet.save(outp)
print('saved', outp, sheet.size)

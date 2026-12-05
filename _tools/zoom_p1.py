import re, os, glob, io, sys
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

def crop(page, box_frac, name, scale=3):
    inum = page_image(pages[page-1])
    im = Image.open(io.BytesIO(objs[inum][1])).convert('RGB')
    W, H = im.size
    x0, y0, x1, y1 = box_frac
    c = im.crop((int(x0*W), int(y0*H), int(x1*W), int(y1*H)))
    c = c.resize((c.width*scale, c.height*scale), Image.LANCZOS)
    d = os.path.join(root, '_tools', 'crops', 'zoom')
    os.makedirs(d, exist_ok=True)
    c.save(os.path.join(d, name + '.png'))
    print(name, c.size, 'from', im.size)

crop(1, (0.55, 0.19, 0.72, 0.26), 'p1_ore_8078', 3)
crop(1, (0.33, 0.47, 0.47, 0.52), 'p1_ore_8563', 4)
crop(1, (0.84, 0.30, 0.92, 0.50), 'p1_well_column_8564', 3)
crop(1, (0.28, 0.06, 0.40, 0.16), 'p1_well_8565_top', 4)

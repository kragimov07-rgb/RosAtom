import re, os, glob, io
from PIL import Image, ImageDraw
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

want = [11, 28, 37, 56]
CELL = 1100
sheet = Image.new('RGB', (CELL*2, CELL*2), 'white')
dr = ImageDraw.Draw(sheet)
for idx, i in enumerate(want):
    inum = page_image(pages[i-1])
    im = Image.open(io.BytesIO(objs[inum][1])); im.draft('RGB', (CELL, CELL)); im = im.convert('RGB')
    r = min((CELL-30)/im.width, (CELL-30)/im.height)
    t = im.resize((max(1,int(im.width*r)), max(1,int(im.height*r))), Image.LANCZOS)
    cx, cy = (idx % 2)*CELL, (idx // 2)*CELL
    sheet.paste(t, (cx+15, cy+15))
    dr.rectangle([cx, cy, cx+CELL-1, cy+CELL-1], outline=(150,150,150))
    dr.text((cx+18, cy+CELL-18), 'p%d' % i, fill=(200,0,0))
out = os.path.join(root, '_tools', 'crops', 'check_pages.png')
sheet.save(out)
print('saved', out)

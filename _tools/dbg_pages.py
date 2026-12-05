import re, os, glob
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

rm = re.search(rb'/Root\s+(\d+)\s+0\s+R', data)
rdic = objs[int(rm.group(1))][0]
print('ROOT:', rdic[:300])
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
m = re.search(rb'/Pages\s+(\d+)\s+0\s+R', rdic)
walk(int(m.group(1)))
print('n pages', len(pages))
for pnum in pages[:3]:
    print('--- page obj', pnum)
    print(objs[pnum][0][:500])
# find any image object and print its dict
for num, (d, r) in objs.items():
    if b'/Subtype /Image' in d or b'/Subtype/Image' in d:
        print('--- image obj', num, d[:300])
        break
# print first page contents stream
print('--- contents of page 1')
dic = objs[pages[0]][0]
cm = re.search(rb'/Contents\s+(\d+)\s+0\s+R', dic)
print('contents ref', cm.group(1) if cm else None)
if cm:
    import zlib
    dd, rr = objs[int(cm.group(1))]
    print(dd[:200])
    try:
        print(zlib.decompress(rr)[:600])
    except Exception as e:
        print('raw', rr[:400])

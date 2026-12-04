import re, os, glob, zlib, io
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdf_path = glob.glob(os.path.join(root, '*.pdf'))[0]
data = open(pdf_path, 'rb').read()
out = io.StringIO()
def P(*a): print(*a, file=out)

objs = {}
for m in re.finditer(rb'(\d+)\s+(\d+)\s+obj\b', data):
    num = int(m.group(1))
    start = m.end()
    e = data.find(b'endobj', start)
    if e < 0: continue
    body = data[start:e]
    si = body.find(b'stream')
    if si >= 0:
        dic = body[:si]; s = si + 6
        if body[s:s+2] == b'\r\n': s += 2
        elif body[s:s+1] in (b'\n', b'\r'): s += 1
        e2 = body.rfind(b'endstream')
        raw = body[s:e2] if e2 > 0 else body[s:]
        objs[num] = (dic, raw)
    else:
        objs[num] = (body, None)
P('objects:', len(objs))
P('page1 dic:', objs[1][0][:400])

def dec(num):
    dic, raw = objs[num]
    if raw is None: return b''
    if b'FlateDecode' in dic:
        try: return zlib.decompress(raw)
        except Exception as e: return b'ERR ' + str(e).encode()
    return raw

dic = objs[1][0]
P('dic1 full:', dic)
cm = re.search(rb'/Contents\s+(\d+)\s+0\s+R', dic)
P('contents ref:', cm.group(1) if cm else None)
if cm:
    st = dec(int(cm.group(1)))
    P('stream len', len(st))
    P(st[:1500])

# check all streams for text operators
cnt = 0
for num,(d,r) in objs.items():
    if r is None: continue
    st = dec(num)
    if b'Tj' in st or b'TJ' in st:
        cnt += 1
P('streams with Tj/TJ:', cnt)
# find a stream with Tm and show 300 bytes
shown = 0
for num,(d,r) in objs.items():
    if r is None: continue
    st = dec(num)
    if b'Tj' in st or b'TJ' in st:
        P('--- obj', num, 'dic', d[:200])
        P(st[:600])
        shown += 1
        if shown >= 2: break
open(os.path.join(root,'_tools','pdf_debug.txt'),'w',encoding='utf-8').write(out.getvalue())
print('ok')

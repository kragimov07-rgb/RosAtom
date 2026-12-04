"""Minimal PDF text extractor (FlateDecode + ToUnicode CMap), no external deps."""
import re, os, glob, zlib, io, sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdf_path = glob.glob(os.path.join(root, '*.pdf'))[0]
data = open(pdf_path, 'rb').read()

# ---------- object scan ----------
objs = {}   # num -> (dict_bytes, stream_bytes or None)
for m in re.finditer(rb'(\d+)\s+(\d+)\s+obj\b', data):
    num = int(m.group(1))
    start = m.end()
    e = data.find(b'endobj', start)
    if e < 0:
        continue
    body = data[start:e]
    si = body.find(b'stream')
    if si >= 0:
        dic = body[:si]
        s = si + 6
        if body[s:s+2] == b'\r\n':
            s += 2
        elif body[s:s+1] in (b'\n', b'\r'):
            s += 1
        e2 = body.rfind(b'endstream')
        raw = body[s:e2] if e2 > 0 else body[s:]
        objs[num] = (dic, raw)
    else:
        objs[num] = (body, None)

def decode_stream(num):
    dic, raw = objs[num]
    if raw is None:
        return None
    if b'FlateDecode' in dic:
        try:
            return zlib.decompress(raw)
        except Exception:
            for trim in (1, 2, 3):
                try:
                    return zlib.decompress(raw[:-trim])
                except Exception:
                    pass
            try:
                return zlib.decompressobj().decompress(raw)
            except Exception:
                return None
    return raw

# ---------- ToUnicode CMap ----------
def parse_tounicode(text):
    cmap = {}
    for m in re.finditer(rb'beginbfchar(.*?)endbfchar', text, re.S):
        for a, b in re.findall(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>', m.group(1)):
            try:
                src = int(a, 16)
                dst = bytes.fromhex(b.decode()).decode('utf-16-be', 'ignore')
                cmap[src] = dst
            except Exception:
                pass
    for m in re.finditer(rb'beginbfrange(.*?)endbfrange', text, re.S):
        blk = m.group(1)
        for a, b, c in re.findall(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>', blk):
            lo, hi = int(a, 16), int(b, 16)
            base = bytes.fromhex(c.decode())
            for i in range(lo, min(hi, lo + 65535) + 1):
                try:
                    v = int.from_bytes(base, 'big') + (i - lo)
                    cmap[i] = v.to_bytes(4, 'big').decode('utf-16-be', 'ignore')
                except Exception:
                    pass
        for a, b, arr in re.findall(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[(.*?)\]', blk, re.S):
            lo = int(a, 16)
            items = re.findall(rb'<([0-9A-Fa-f]+)>', arr)
            for i, it in enumerate(items):
                try:
                    cmap[lo + i] = bytes.fromhex(it.decode()).decode('utf-16-be', 'ignore')
                except Exception:
                    pass
    return cmap

def get_dict_int(dic, key):
    m = re.search(key.encode() + rb'\s+(\d+)\s+0\s+R', dic)
    return int(m.group(1)) if m else None

font_cmap = {}
for num, (dic, raw) in objs.items():
    if b'/ToUnicode' in dic:
        tn = get_dict_int(dic, '/ToUnicode')
        if tn in objs:
            st = decode_stream(tn)
            if st:
                font_cmap[num] = parse_tounicode(st)

# font two-byte detection: /Encoding /Identity-H  or subtype Type0
font_two_byte = {}
for num, (dic, raw) in objs.items():
    if b'/Type' in dic and b'/Font' in dic:
        font_two_byte[num] = b'Type0' in dic or b'Identity-H' in dic

# ---------- page text extraction ----------
def unescape(s):
    out = bytearray(); i = 0
    while i < len(s):
        c = s[i]
        if c == 0x5c and i + 1 < len(s):
            n = s[i+1]
            mp = {ord('n'): 10, ord('r'): 13, ord('t'): 9, ord('b'): 8, ord('f'): 12,
                  ord('('): 40, ord(')'): 41, ord('\\'): 92}
            if n in mp:
                out.append(mp[n]); i += 2; continue
            if 48 <= n <= 55:
                j = i + 1; oct_s = b''
                while j < len(s) and 48 <= s[j] <= 55 and len(oct_s) < 3:
                    oct_s += bytes([s[j]]); j += 1
                out.append(int(oct_s, 8) & 0xFF); i = j; continue
            if n in (10, 13):
                i += 2; continue
            out.append(n); i += 2; continue
        out.append(c); i += 1
    return bytes(out)

def tokenize_text(stream):
    """Yield ('font', name) / ('show', raw_bytes) / ('nl', dy) tokens."""
    i = 0
    n = len(stream)
    font = None
    while i < n:
        c = stream[i:i+1]
        if c == b'/':
            m = re.match(rb'/([A-Za-z0-9#_.+-]+)', stream[i:])
            if m:
                name = m.group(1).decode('latin-1')
                rest = stream[i+m.end(): i+m.end()+12]
                if rest.lstrip().startswith(b'R'):
                    yield ('font', name)
                i += m.end()
                continue
            i += 1; continue
        if c == b'(':
            depth = 1; j = i + 1; buf = bytearray()
            while j < n and depth > 0:
                ch = stream[j]
                if ch == 0x5c:
                    buf.append(ch)
                    if j + 1 < n:
                        buf.append(stream[j+1])
                    j += 2; continue
                if ch == 0x28:
                    depth += 1
                elif ch == 0x29:
                    depth -= 1
                    if depth == 0:
                        j += 1; break
                buf.append(ch); j += 1
            yield ('show', unescape(bytes(buf)))
            i = j; continue
        if c == b'<' and stream[i:i+2] != b'<<':
            j = stream.find(b'>', i)
            if j < 0:
                i += 1; continue
            hx = re.sub(rb'[^0-9A-Fa-f]', b'', stream[i+1:j])
            if len(hx) % 2:
                hx += b'0'
            try:
                yield ('show', bytes.fromhex(hx.decode()))
            except Exception:
                pass
            i = j + 1; continue
        if c in (b'T', b't'):
            m = re.match(rb'(Td|TD|Tm|T\*|TJ|Tj)\b', stream[i:])
            if m:
                op = m.group(1)
                if op in (b'Td', b'TD'):
                    # look back for the two numbers
                    back = stream[max(0, i-60):i]
                    nums = re.findall(rb'(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$', back.strip())
                    if nums:
                        yield ('nl', float(nums[-1][1]))
                elif op == b'Tm':
                    back = stream[max(0, i-90):i]
                    nums = re.findall(rb'(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$', back.strip())
                    if nums:
                        yield ('nl', float(nums[-1][5]))
                i += m.end(); continue
        i += 1

def decode_show(raw, fnum):
    cmap = font_cmap.get(fnum, {})
    two = font_two_byte.get(fnum, True)
    out = []
    if two:
        for k in range(0, len(raw) - 1, 2):
            cid = (raw[k] << 8) | raw[k+1]
            out.append(cmap.get(cid, ''))
    else:
        for ch in raw:
            out.append(cmap.get(ch, chr(ch) if 32 <= ch < 127 else ''))
    return ''.join(out)

# page tree order
def collect_pages():
    root_obj = None
    m = re.search(rb'/Root\s+(\d+)\s+0\s+R', data[-2000:]) or re.search(rb'/Root\s+(\d+)\s+0\s+R', data)
    pages = []
    if m:
        root_obj = int(m.group(1))
        rdic = objs.get(root_obj, (b'', None))[0]
        pn = get_dict_int(rdic, '/Pages')
        order = []
        def walk(num, depth=0):
            if depth > 8:
                return
            dic = objs.get(num, (b'', None))[0]
            kids = re.search(rb'/Kids\s*\[(.*?)\]', dic, re.S)
            if kids:
                for k in re.finditer(rb'(\d+)\s+0\s+R', kids.group(1)):
                    walk(int(k.group(1)), depth + 1)
            else:
                order.append(num)
        if pn:
            walk(pn)
        pages = order
    if not pages:
        pages = [n for n, (d, r) in objs.items() if re.search(rb'/Type\s*/Page[^s]', d)]
        pages.sort()
    return pages

pages = collect_pages()

def page_resource_fonts(pnum):
    dic = objs[pnum][0]
    mapping = {}
    res = dic
    rm = re.search(rb'/Resources\s+(\d+)\s+0\s+R', dic)
    if rm:
        res = objs.get(int(rm.group(1)), (b'', None))[0]
    fm = re.search(rb'/Font\s*<<(.*?)>>', res, re.S)
    if not fm:
        fr = re.search(rb'/Font\s+(\d+)\s+0\s+R', res)
        if fr:
            fdic = objs.get(int(fr.group(1)), (b'', None))[0]
            fm = re.search(rb'<<(.*?)>>\s*$', fdic, re.S)
    if fm:
        for a, b in re.findall(rb'/([A-Za-z0-9#_.+-]+)\s+(\d+)\s+0\s+R', fm.group(1)):
            mapping[a.decode('latin-1')] = int(b)
    else:
        for a, b in re.findall(rb'/([A-Za-z0-9#_.+-]+)\s+(\d+)\s+0\s+R', res):
            pass
    return mapping

result = []
for idx, pnum in enumerate(pages, 1):
    dic = objs[pnum][0]
    cnums = []
    cm = re.search(rb'/Contents\s*\[(.*?)\]', dic, re.S)
    if cm:
        cnums = [int(x) for x in re.findall(rb'(\d+)\s+0\s+R', cm.group(1))]
    else:
        cm = re.search(rb'/Contents\s+(\d+)\s+0\s+R', dic)
        if cm:
            cnums = [int(cm.group(1))]
    fonts = page_resource_fonts(pnum)
    chunks = []
    lines = []
    cur = []
    fname = None
    last_y = None
    for cn in cnums:
        st = decode_stream(cn)
        if not st:
            continue
        for tok in tokenize_text(st):
            if tok[0] == 'font':
                fname = fonts.get(tok[1])
            elif tok[0] == 'show':
                cur.append(decode_show(tok[1], fname))
            elif tok[0] == 'nl':
                pass
    text = ''.join(cur)
    result.append((idx, pnum, text))

out = io.StringIO()
for idx, pnum, text in result:
    out.write(f'\n\n===== PAGE {idx} (obj {pnum}) =====\n')
    out.write(text)

open(os.path.join(root, '_tools', 'pdf_text_raw.txt'), 'w', encoding='utf-8').write(out.getvalue())
print('pages:', len(result))

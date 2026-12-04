"""PDF text extractor v2: proper tokenizer, Tf handling, ToUnicode + Differences fallback."""
import re, os, glob, zlib, io

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdf_path = glob.glob(os.path.join(root, '*.pdf'))[0]
data = open(pdf_path, 'rb').read()
LOG = io.StringIO()
def P(*a): print(*a, file=LOG)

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

def dec_stream(num):
    if num not in objs: return b''
    dic, raw = objs[num]
    if raw is None: return b''
    if b'FlateDecode' in dic:
        for trim in (0, 1, 2, 3):
            try: return zlib.decompress(raw[:len(raw)-trim] if trim else raw)
            except Exception: pass
        try: return zlib.decompressobj().decompress(raw)
        except Exception: return b''
    return raw

# ---------------- ToUnicode ----------------
def parse_tounicode(text):
    cmap = {}
    for m in re.finditer(rb'beginbfchar(.*?)endbfchar', text, re.S):
        for a, b in re.findall(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>', m.group(1)):
            try: cmap[int(a, 16)] = bytes.fromhex(b.decode()).decode('utf-16-be', 'ignore')
            except Exception: pass
    for m in re.finditer(rb'beginbfrange(.*?)endbfrange', text, re.S):
        blk = m.group(1)
        for a, b, c in re.findall(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>', blk):
            lo, hi = int(a, 16), int(b, 16); base = int(c, 16)
            for i in range(lo, min(hi, lo + 4000) + 1):
                cmap[i] = chr(base + (i - lo))
        for a, b, arr in re.findall(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[(.*?)\]', blk, re.S):
            lo = int(a, 16)
            for i, it in enumerate(re.findall(rb'<([0-9A-Fa-f]+)>', arr)):
                try: cmap[lo + i] = bytes.fromhex(it.decode()).decode('utf-16-be', 'ignore')
                except Exception: pass
    return cmap

# glyph-name -> unicode (subset of AGL)
GLYPHS = {
 'space':' ','exclam':'!','quotedbl':'"','numbersign':'#','dollar':'$','percent':'%',
 'ampersand':'&','quotesingle':"'",'parenleft':'(','parenright':')','asterisk':'*',
 'plus':'+','comma':',','hyphen':'-','period':'.','slash':'/','zero':'0','one':'1',
 'two':'2','three':'3','four':'4','five':'5','six':'6','seven':'7','eight':'8','nine':'9',
 'colon':':','semicolon':';','less':'<','equal':'=','greater':'>','question':'?','at':'@',
 'bracketleft':'[','backslash':'\\','bracketright':']','asciicircum':'^','underscore':'_',
 'grave':'`','braceleft':'{','bar':'|','braceright':'}','asciitilde':'~','endash':'\u2013',
 'emdash':'\u2014','quoteright':'\u2019','quoteleft':'\u2018','quotedblleft':'\u201c',
 'quotedblright':'\u201d','bullet':'\u2022','degree':'\u00b0','plusminus':'\u00b1',
 'emdash':'\u2014','ellipsis':'\u2026','nbspace':'\u00a0','sfthyphen':'\u00ad',
}
for c in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ':
    GLYPHS[c] = c

def glyph_to_unicode(name):
    if name in GLYPHS: return GLYPHS[name]
    if name.startswith('uni') and len(name) >= 7:
        try: return chr(int(name[3:7], 16))
        except Exception: pass
    m = re.match(r'u([0-9A-Fa-f]{4,6})$', name)
    if m:
        try: return chr(int(m.group(1), 16))
        except Exception: pass
    for pref in ('afii', 'g', 'cid'):
        if name.startswith(pref) and name[len(pref):].isdigit():
            return ''
    return ''

# ---------------- fonts ----------------
fonts = {}   # obj -> dict(cmapping, two_byte)
for num, (dic, raw) in objs.items():
    if not (re.search(rb'/Type\s*/Font', dic)):
        continue
    info = {'cmap': {}, 'two': b'Type0' in dic}
    tn = re.search(rb'/ToUnicode\s+(\d+)\s+0\s+R', dic)
    if tn:
        info['cmap'] = parse_tounicode(dec_stream(int(tn.group(1))))
    # Encoding / Differences
    enc_ref = re.search(rb'/Encoding\s+(\d+)\s+0\s+R', dic)
    enc_txt = b''
    if enc_ref:
        enc_txt = objs.get(int(enc_ref.group(1)), (b'', None))[0]
    else:
        m = re.search(rb'/Encoding\s*<<(.*?)>>', dic, re.S)
        if m: enc_txt = m.group(1)
    dm = re.search(rb'/Differences\s*\[(.*?)\]', enc_txt, re.S)
    if dm:
        cur = 0
        for tok in re.finditer(rb'(\d+)|/([A-Za-z0-9#_.+:-]+)', dm.group(1)):
            if tok.group(1):
                cur = int(tok.group(1))
            else:
                name = tok.group(2).decode('latin-1')
                u = glyph_to_unicode(name)
                if u and cur not in info['cmap']:
                    info['cmap'][cur] = u
                cur += 1
    fonts[num] = info

P('fonts found:', len(fonts))
for k, v in list(fonts.items())[:6]:
    P(' font obj', k, 'two_byte', v['two'], 'cmap size', len(v['cmap']))

def page_fonts(pnum):
    dic = objs[pnum][0]
    res = dic
    rm = re.search(rb'/Resources\s+(\d+)\s+0\s+R', dic)
    if rm: res = objs.get(int(rm.group(1)), (b'', None))[0]
    fm = re.search(rb'/Font\s*<<(.*?)>>', res, re.S)
    txt = b''
    if fm: txt = fm.group(1)
    else:
        fr = re.search(rb'/Font\s+(\d+)\s+0\s+R', res)
        if fr: txt = objs.get(int(fr.group(1)), (b'', None))[0]
    return {a.decode('latin-1'): int(b) for a, b in re.findall(rb'/([A-Za-z0-9#_.+-]+)\s+(\d+)\s+0\s+R', txt)}

# ---------------- tokenizer ----------------
TOKEN_RE = re.compile(rb'''
    (?P<str>\((?:\\.|[^\\()]|\((?:\\.|[^\\()])*\))*\))
  | (?P<hex><[0-9A-Fa-f\s]*>)
  | (?P<name>/[A-Za-z0-9#_.+:-]*)
  | (?P<num>[-+]?\d*\.?\d+)
  | (?P<op>[A-Za-z'"*]+)
  | (?P<arr>[\[\]])
''', re.X)

def unescape(s):
    out = bytearray(); i = 0
    while i < len(s):
        c = s[i]
        if c == 0x5c and i + 1 < len(s):
            n = s[i+1]
            mp = {110: 10, 114: 13, 116: 9, 98: 8, 102: 12, 40: 40, 41: 41, 92: 92}
            if n in mp: out.append(mp[n]); i += 2; continue
            if 48 <= n <= 55:
                j = i + 1; o = b''
                while j < len(s) and 48 <= s[j] <= 55 and len(o) < 3:
                    o += bytes([s[j]]); j += 1
                out.append(int(o, 8) & 0xFF); i = j; continue
            if n in (10, 13): i += 2; continue
            out.append(n); i += 2; continue
        out.append(c); i += 1
    return bytes(out)

def decode_bytes(raw, fobj):
    info = fonts.get(fobj, {'cmap': {}, 'two': True})
    cmap = info['cmap']; two = info['two']
    out = []
    if two:
        for k in range(0, len(raw) - 1, 2):
            cid = (raw[k] << 8) | raw[k+1]
            out.append(cmap.get(cid, ''))
    else:
        for ch in raw:
            out.append(cmap.get(ch, chr(ch) if 32 <= ch < 127 else ''))
    return ''.join(out)

def extract(pnum):
    dic = objs[pnum][0]
    cnums = []
    cm = re.search(rb'/Contents\s*\[(.*?)\]', dic, re.S)
    if cm: cnums = [int(x) for x in re.findall(rb'(\d+)\s+0\s+R', cm.group(1))]
    else:
        cm = re.search(rb'/Contents\s+(\d+)\s+0\s+R', dic)
        if cm: cnums = [int(cm.group(1))]
    fmap = page_fonts(pnum)
    parts = []
    cur_font = None
    stack = []          # operand stack
    pending = []        # text fragments since last position move
    last_y = None
    def flush():
        nonlocal pending
        if pending:
            parts.append(''.join(pending))
            pending = []
    for cn in cnums:
        st = dec_stream(cn)
        for m in TOKEN_RE.finditer(st):
            kind = m.lastgroup
            val = m.group()
            if kind == 'str':
                stack.append(('str', unescape(val[1:-1])))
            elif kind == 'hex':
                hx = re.sub(rb'[^0-9A-Fa-f]', b'', val[1:-1])
                if len(hx) % 2: hx += b'0'
                try: stack.append(('str', bytes.fromhex(hx.decode())))
                except Exception: stack.append(('str', b''))
            elif kind == 'name':
                stack.append(('name', val[1:].decode('latin-1')))
            elif kind == 'num':
                try: stack.append(('num', float(val)))
                except Exception: stack.append(('num', 0.0))
            elif kind == 'arr':
                stack.append((val.decode(), None))
            elif kind == 'op':
                op = val.decode()
                if op == 'Tf':
                    names = [x for x in stack if x[0] == 'name']
                    if names:
                        cur_font = fmap.get(names[-1][1])
                elif op == 'Tj' or op == "'" or op == '"':
                    ss = [x for x in stack if x[0] == 'str']
                    if ss: pending.append(decode_bytes(ss[-1][1], cur_font))
                elif op == 'TJ':
                    for x in stack:
                        if x[0] == 'str':
                            pending.append(decode_bytes(x[1], cur_font))
                elif op in ('Td', 'TD'):
                    nn = [x[1] for x in stack if x[0] == 'num']
                    if len(nn) >= 2 and abs(nn[-1]) > 0.01:
                        flush(); parts.append('\n')
                elif op == 'Tm':
                    nn = [x[1] for x in stack if x[0] == 'num']
                    if len(nn) >= 6:
                        if last_y is None or abs(nn[-1] - last_y) > 0.01:
                            flush(); parts.append('\n')
                        last_y = nn[-1]
                elif op == 'T*':
                    flush(); parts.append('\n')
                elif op == 'ET':
                    flush()
                stack = []
    flush()
    return ''.join(parts)

# page order
pages = []
rm = re.search(rb'/Root\s+(\d+)\s+0\s+R', data)
if rm:
    rdic = objs.get(int(rm.group(1)), (b'', None))[0]
    pn = re.search(rb'/Pages\s+(\d+)\s+0\s+R', rdic)
    def walk(num, depth=0):
        if depth > 8 or num not in objs: return
        dic = objs[num][0]
        kids = re.search(rb'/Kids\s*\[(.*?)\]', dic, re.S)
        if kids:
            for k in re.finditer(rb'(\d+)\s+0\s+R', kids.group(1)):
                walk(int(k.group(1)), depth + 1)
        else:
            pages.append(num)
    if pn: walk(int(pn.group(1)))
if not pages:
    pages = sorted(n for n, (d, r) in objs.items() if re.search(rb'/Type\s*/Page[^s]', d))

out = io.StringIO()
for i, pnum in enumerate(pages, 1):
    t = extract(pnum)
    out.write(f'\n\n===== PAGE {i} =====\n')
    out.write(re.sub(r'\n{2,}', '\n', t))

open(os.path.join(root, '_tools', 'pdf_text.txt'), 'w', encoding='utf-8').write(out.getvalue())
open(os.path.join(root, '_tools', 'pdf_log.txt'), 'w', encoding='utf-8').write(LOG.getvalue())
print('pages', len(pages), 'chars', len(out.getvalue()))

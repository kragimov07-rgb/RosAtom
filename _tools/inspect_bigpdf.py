import re, os, glob, io, zlib

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdfs = [p for p in glob.glob(os.path.join(root, '*.pdf')) if os.path.getsize(p) > 50_000_000]
p = pdfs[0]
size = os.path.getsize(p)
b = open(p, 'rb').read(6_000_000)  # head only for quick facts
full = open(p, 'rb')
data = full.read()
out = io.StringIO()
def P(*a): print(*a, file=out)

P('file:', os.path.basename(p), f'{size/1e6:.1f} MB', 'bytes', size)
P('header:', data[:17])
P('version:', re.findall(rb'%PDF-(\d\.\d)', data[:20]))
P('pages /Type/Page:', len(re.findall(rb'/Type\s*/Page[^s]', data)))
P('objstm (compressed obj streams):', len(re.findall(rb'/Type\s*/ObjStm', data)))
P('images /Subtype/Image:', len(re.findall(rb'/Subtype\s*/Image', data)))
P('DCTDecode:', len(re.findall(rb'/DCTDecode', data)))
P('JPXDecode:', len(re.findall(rb'/JPXDecode', data)))
P('CCITTFaxDecode:', len(re.findall(rb'/CCITTFaxDecode', data)))
P('JBIG2Decode:', len(re.findall(rb'/JBIG2Decode', data)))
P('FlateDecode:', len(re.findall(rb'/FlateDecode', data)))
P('fonts:', len(re.findall(rb'/Type\s*/Font', data)))
P('ToUnicode:', len(re.findall(rb'/ToUnicode', data)))
P('Linearized:', b'Linearized' in data[:2000])
P('/Producer:', re.findall(rb'/Producer\s*\(([^)]{0,120})\)', data)[:3])
P('/Creator:', re.findall(rb'/Creator\s*\(([^)]{0,120})\)', data)[:3])
P('/Title:', re.findall(rb'/Title\s*\(([^)]{0,120})\)', data)[:3])
P('tail:', data[-200:])

# page sizes
sizes = re.findall(rb'/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]', data)
from collections import Counter
c = Counter()
for x0, y0, x1, y1 in sizes:
    w = round(float(x1) - float(x0)); h = round(float(y1) - float(y0))
    c[(w, h)] += 1
P('MediaBox sizes:', len(sizes), dict(c))

# image dims
dims = re.findall(rb'/Subtype\s*/Image[^>]*?/Width\s+(\d+)[^>]*?/Height\s+(\d+)', data)
P('image dims samples:', Counter(dims).most_common(8))

open(os.path.join(root, '_tools', 'bigpdf_structure.txt'), 'w', encoding='utf-8').write(out.getvalue())
print('ok', len(data)/1e6, 'MB scanned')

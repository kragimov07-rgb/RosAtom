import re, os, glob, sys, io, json

out = io.StringIO()
def P(*a):
    print(*a, file=out)

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdfs = glob.glob(os.path.join(root, '*.pdf'))
P('pdfs:', [os.path.basename(x) for x in pdfs])
p = pdfs[0]
b = open(p, 'rb').read()
P('size', len(b))
P('header', b[:20])
P('pages(/Type /Page)', len(re.findall(rb'/Type\s*/Page[^s]', b)))
P('images', len(re.findall(rb'/Subtype\s*/Image', b)))
P('fonts', len(re.findall(rb'/Type\s*/Font', b)))
P('ToUnicode', len(re.findall(rb'/ToUnicode', b)))
P('FlateDecode', len(re.findall(rb'/FlateDecode', b)))
P('DCTDecode', len(re.findall(rb'/DCTDecode', b)))
P('Producer', re.findall(rb'/Producer\s*\(([^)]{0,80})\)', b)[:3])
P('Creator', re.findall(rb'/Creator\s*\(([^)]{0,80})\)', b)[:3])
P('Count', re.findall(rb'/Count\s+(\d+)', b)[:5])
P('tail', b[-260:])

d = os.path.join(root, '_tools')
open(os.path.join(d, 'pdf_structure.txt'), 'w', encoding='utf-8').write(out.getvalue())
print('done')

"""Диагностика: что происходит в окрестности стволов 7351 (x≈1036) и 7322 (x≈2311)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from axcore.imaging import colored_mask, ink_mask, luma, runs_with_gaps, to_array

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img = Image.open(os.path.join(ROOT, "Разрез_1.jpg")).convert("RGB")
ink = ink_mask(img)
color = colored_mask(img, sat=70, min_lum=30) & (luma(to_array(img)) < 235)
struct = ink | color
h, w = ink.shape
print("size", w, h)

for label, x0, x1 in [("7351", 1010, 1055), ("7322", 2290, 2340), ("7321", 1495, 1525)]:
    print(f"\n=== {label} ===")
    print("  x  inkcnt structcnt  longest_struct_run  top..bottom   ink_in_run")
    for x in range(x0, x1):
        col = struct[:, x]
        ln, top, bot = 0, -1, -1
        for s, e in runs_with_gaps(col, 5):
            if e - s > ln:
                ln, top, bot = e - s, s, e
        print(f"  {x}  {int(ink[:,x].sum()):5d} {int(struct[:,x].sum()):6d}   {ln:6d}  {top:5d}..{bot:5d}  {int(ink[top:bot+1,x].sum()) if ln>0 else 0:5d}")

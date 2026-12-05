"""Диагностика v3: где именно рвётся ствол (сегменты и разрывы)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from axcore.imaging import ink_mask, runs_with_gaps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img = Image.open(os.path.join(ROOT, "Разрез_1.jpg")).convert("RGB")
ink = ink_mask(img)

for label, x in [("7321", 1510), ("7322", 2292), ("7351", 1028), ("7320", 633)]:
    lo, hi = x - 1, x + 2
    col = ink[:, lo:hi].any(axis=1)
    runs = runs_with_gaps(col, 2)
    runs = [(s, e) for s, e in runs if e - s >= 20]
    print(f"\n=== {label} x={x} ===")
    prev_end = None
    for s, e in runs:
        gap = "" if prev_end is None else f"  разрыв {s - prev_end - 1} px"
        print(f"   {s:5d} .. {e:5d}   len={e-s+1:4d}{gap}")
        prev_end = e

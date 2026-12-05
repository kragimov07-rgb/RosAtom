"""Диагностика по конкретным скважинам: где отваливается детектор."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from axcore.imaging import colored_mask, ink_mask, luma, to_array
from axcore import wells as W

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img = Image.open(os.path.join(ROOT, "Разрез_1.jpg")).convert("RGB")
ink = ink_mask(img)
a = to_array(img)
color = colored_mask(img, sat=70, min_lum=30) & (luma(a) < 235)
struct = ink | color
h, w = ink.shape
ylo, yhi = int(0.04 * h), int(0.97 * h)
colcount = struct[ylo:yhi, :].sum(axis=0)

for label, x in [("7320", 633), ("7351", 1030), ("7322", 2291)]:
    print(f"\n=== {label} x={x} ===")
    print("  colcount:", int(colcount[x]), " band_h:", yhi - ylo)
    y_seed = W._seed_position(struct, x, ylo, yhi)
    print("  seed y:", y_seed)
    top, bottom, path = W._track(struct, x, y_seed, ylo, yhi, win=4, max_gap=5)
    xs = np.array(path)
    print(f"  track: top={top} bottom={bottom} len={bottom-top}")
    print("  xs: first", xs[:3], "... last", xs[-3:])
    hr, hw = W._head_base(ink, top, int(xs[0]), half=45, span=36)
    print("  head_base:", hr, hw)
    t2 = hr if hr is not None and hr > top + 2 else top
    ys = np.arange(t2, bottom + 1)
    xs2 = np.clip(np.rint(xs[-len(ys):]).astype(int), 0, w - 1) if len(xs) >= len(ys) else None
    if xs2 is not None:
        print(f"  len={bottom-t2} ink_frac={ink[ys, xs2].mean():.3f}")

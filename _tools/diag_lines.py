"""Диагностика v2: детектор линий по локальному контрасту (не по абсолютной яркости)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from axcore.imaging import luma, runs_with_gaps, to_array

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img = Image.open(os.path.join(ROOT, "Разрез_1.jpg")).convert("RGB")
y = luma(to_array(img)).astype(np.float32)
h, w = y.shape

half = 12
cs = np.cumsum(np.pad(y, ((0, 0), (1, 0)), mode="constant"), axis=1)
# горизонтальное среднее в окне [x-half, x+half]
x0 = np.clip(np.arange(w) - half, 0, w - 1)
x1 = np.clip(np.arange(w) + half + 1, 0, w)
mean = (cs[:, x1] - cs[:, x0]) / np.maximum(1, (x1 - x0))[None, :]
resp = mean - y

for thr in (30, 45, 60):
    mask = resp > thr
    print(f"\n=== thr={thr} ===  density={mask.mean():.4f}")
    for label, x in [("7320", 633), ("7351", 1025), ("7351b", 1030), ("7321", 1509),
                     ("7350", 1805), ("7322", 2291), ("7323", 3021)]:
        col = mask[:, x]
        ln, top, bot = 0, -1, -1
        for s, e in runs_with_gaps(col, 6):
            if e - s > ln:
                ln, top, bot = e - s, s, e
        print(f"  {label:6s} x={x:5d}  run={ln:5d}  {top:5d}..{bot:5d}  colsum={int(col.sum()):5d}")

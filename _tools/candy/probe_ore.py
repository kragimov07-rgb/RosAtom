"""Быстрая проверка контурного определения категории руды (без OCR).

Повторяет логику section_geology.suggestions (строки 240-258) для трёх рудных
скважин, используя уже сохранённую разметку review.json + исходный растр.
"""
import json
import cv2
import numpy as np
from PIL import Image

IMG = r"Разрез_1.jpg"
JSON = r"_tools/candy/review.json"

# cv2.imread падает на кириллическом пути — читаем через PIL, переводим в BGR
rgb = np.asarray(Image.open(IMG).convert("RGB"))
image = rgb[:, :, ::-1].copy()
height, width = image.shape[:2]
project = json.load(open(JSON, encoding="utf-8"))
prof = project["profiles"][0]

for well in prof["wells"]:
    intervals = well.get("ore_intervals") or []
    if not intervals:
        continue
    x1, top = well["mouth_px"]
    x2, bottom = well["bottom_px"]
    depth = well.get("depth_m")
    scale = depth / (bottom - top) if depth else 0
    left = max(0, min(x1, x2) - 65)
    strip = image[top:bottom + 1, left:min(width, max(x1, x2) + 66)]
    b, g, r = cv2.split(strip.astype(np.int16))
    offsets = np.rint(x1 - left + (x2 - x1) * np.arange(len(strip)) / (bottom - top)).astype(int)
    dx = np.arange(strip.shape[1])[None, :] - offsets[:, None]
    found = []
    for category, mask in ((">=0.01", (r - g > 30) & (r - b > 30)), ("<0.01", (g - r > 25) & (g - b > 20))):
        around = (mask & (dx < -2)).sum(1) >= 5
        around &= (mask & (dx > 2)).sum(1) >= 5
        for comp in np.split(np.flatnonzero(around), np.flatnonzero(np.diff(np.flatnonzero(around)) > 2) + 1):
            if len(comp) < 3:
                continue
            found.append((category, round(float(comp[0]) * scale, 3), round(float(comp[-1]) * scale, 3)))
    print(f"{well['number']}: scale={scale:.4f} м/px")
    for row in intervals:
        t, bd, grade = row["top_depth_m"], row["bottom_depth_m"], row["grade_percent"]
        print(f"   подпись {t}-{bd}  U={grade}  (категория по содержанию {'>=0.01' if grade>=.01 else '<0.01'})")
    for c in found:
        print(f"   контур {c[0]}: {c[1]}-{c[2]}")
    print()

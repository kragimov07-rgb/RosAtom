"""Проверка Ф1 на эталонном листе: стволы + визуальный оверлей.

Запуск: python tools/check_razrez1.py [--overlay out.png]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image

from axcore import qa
from axcore.wells import detect_trunks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GROUND_TRUTH = [
    (7320, 89.5, 633),
    (7351, 104.4, 1024),
    (7321, 101.1, 1509),
    (7350, 103.7, 1806),
    (7322, 100.1, 2291),
    (7323, 85.6, 3022),
]
SCALE = 50.0 / 394.0  # 1:1000 по штампу


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", default=os.path.join(ROOT, "_tools", "crops", "overlay_razrez1.png"))
    args = ap.parse_args()

    img = Image.open(os.path.join(ROOT, "Разрез_1.jpg")).convert("RGB")
    trunks = detect_trunks(img)
    print(f"лист {img.width}x{img.height} · стволов найдено: {len(trunks)} из 6\n")
    print("  скв    x   top  bottom  len   ink  | depth_px  label   diff")
    print("  " + "-" * 62)

    used, hits, errs = set(), 0, []
    for num, depth, x_exp in GROUND_TRUTH:
        cand = [(abs(t.x - x_exp), i, t) for i, t in enumerate(trunks) if i not in used]
        cand = [c for c in cand if c[0] <= 120]
        if not cand:
            print(f"  {num}  --- не найден (ожидался x≈{x_exp})")
            continue
        _, idx, t = min(cand, key=lambda c: c[0])
        used.add(idx)
        calc = t.length * SCALE
        diff = calc - depth
        errs.append(abs(diff))
        ok = abs(diff) <= 1.5
        hits += ok
        print(f"  {num} {t.x:5d} {t.top:5d} {t.bottom:6d} {t.length:5d} {t.ink_frac:5.2f} "
              f"| {calc:8.2f} {depth:6.1f} {diff:+6.2f}  {'OK' if ok else '!!'}")

    print(f"\n  совпало (±1.5 м): {hits} из 6; макс. ошибка {max(errs):.2f} м" if errs else "")
    qa.draw_trunks(img, trunks, scale_m_per_px=SCALE, out_path=args.overlay)
    print(f"  оверлей: {os.path.relpath(args.overlay, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Проверка геометрии стволов на «Разрез_1» против известных подписей.

Валидация не требует OCR: глубины скважин известны из листа/эталона. Если
масштаб найден верно (0,1266 м/px по штампу 1:1000), то
    глубина = длина_створа_px * 0.1266
должна совпасть с подписью. Это проверяет одновременно детектор стволов
и масштаб — по шести независимым опорам.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image

from axcore.wells import detect_trunks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# номер, устье, глубина по подписи, ожидаемое положение вдоль профиля (px)
GROUND_TRUTH = [
    (7320, 1145.50, 89.5, 633),
    (7351, 1149.50, 104.4, 1036),
    (7321, 1154.60, 101.1, 1509),
    (7350, 1158.70, 103.7, 1806),
    (7322, 1161.90, 100.1, 2311),
    (7323, 1167.80, 85.6, 3022),
]

SCALE_M_PER_PX = 50.0 / 394.0  # по штампу 1:1000: 50 м = 394 px


def main() -> int:
    img = Image.open(os.path.join(ROOT, "Разрез_1.jpg")).convert("RGB")
    W, H = img.size
    trunks = detect_trunks(img)
    print(f"лист: {W}x{H} px · найдено стволов: {len(trunks)} (ожидается 6)\n")
    print("  скв    x    top  bottom  len  ink   foot  | depth_px  label  diff  m/px")
    print("  " + "-" * 76)

    used: set[int] = set()
    hits, errors, mpps = 0, [], []
    for num, ustie, depth, x_expect in GROUND_TRUTH:
        cand = [(abs(t.x - x_expect), i, t) for i, t in enumerate(trunks) if i not in used]
        cand = [c for c in cand if c[0] <= 100]
        if not cand:
            print(f"  {num}   ---  не найден (ожидался x≈{x_expect})")
            continue
        _, idx, t = min(cand, key=lambda c: c[0])
        used.add(idx)
        calc = t.length * SCALE_M_PER_PX
        diff = calc - depth
        mpp = depth / t.length
        mpps.append(mpp)
        errors.append(abs(diff))
        ok = abs(diff) <= 1.5
        hits += ok
        print(f"  {num}  {t.x:5d} {t.top:4d} {t.bottom:6d} {t.length:5d} "
              f"{t.ink_frac:4.2f} {t.foot_width:5d}  | {calc:8.2f} {depth:6.1f} "
              f"{diff:+6.2f} {mpp:.4f}  {'OK' if ok else '!!'}")

    extra = [t for i, t in enumerate(trunks) if i not in used]
    if extra:
        print("\n  лишние находки (кандидаты в ложные срабатывания):")
        for t in extra:
            print(f"    x={t.x} y={t.top}..{t.bottom} len={t.length} "
                  f"head={t.head_width} foot={t.foot_width}")

    print()
    print(f"  совпало с подписью (±1.5 м): {hits} из {len(GROUND_TRUTH)}")
    if mpps:
        mean = sum(mpps) / len(mpps)
        print(f"  масштаб по скважинам: среднее {mean:.4f} м/px, "
              f"разброс {max(mpps)-min(mpps):.4f}, "
              f"макс. ошибка {max(errors):.2f} м")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

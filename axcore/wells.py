"""Поиск стволов скважин на растровом геологическом разрезе.

Ствол — тонкая (1-3 px) вертикальная чёрная линия длиной от сотен до тысяч
пикселей; сверху устье (треугольник), снизу забой (короткая «подошва»).

Три проблемы, которые алгоритм обязан пережить:

1. **Каротажные кривые поверх ствола.** Красная/зелёная кривая нарисована
   поверх чёрной линии и «режет» её. Решение — «структурная» маска
   (чёрные чернила ИЛИ яркие цветные): цветная кривая закрывает разрыв,
   а белый зазор между подписью и устьем — нет.
2. **Наклон ствола, разный у разных скважин.** На реальных листах одна линия
   вертикальна, соседняя дрейфует на 8-15 px по высоте (чертёж собран из
   отдельных линий). Поэтому глобальное выпрямление листа не работает:
   наклон ищется отдельно для каждой линии мини-Hough-преобразованием
   (перебор наклонов + суммирование по колонкам на уменьшенной копии).
3. **Соседние вертикали** (литологическая колонка, штамп, рамка). Отсекаются
   проверками «треугольник устья» и «подошва забоя» в долях ширины листа.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .imaging import colored_mask, ink_mask, luma, runs_with_gaps, to_array
from .terminal import terminal_tick

__all__ = ["Trunk", "detect_trunks", "terminal_tick"]


@dataclass
class Trunk:
    x: int                 # абсцисса устья (в исходном растре)
    top: int
    bottom: int
    length: int
    slope: float = 0.0     # dx/dy: наклон ствола
    ink_frac: float = 0.0
    foot_width: int = 0
    head_width: int = 0

    def x_at(self, y: int) -> int:
        """Абсцисса ствола на высоте y."""
        return int(round(self.x + self.slope * (y - self.top)))

    @property
    def score(self) -> float:
        return (
            (1.0 if self.head_width else 0.0) * 2.0
            + (1.0 if self.foot_width else 0.0)
            + self.length / 1000.0
            + self.ink_frac
        )

    def as_dict(self) -> dict:
        return {
            "x": self.x, "top": self.top, "bottom": self.bottom,
            "length": self.length, "slope": round(self.slope, 5),
            "ink_frac": round(self.ink_frac, 3),
            "foot": self.foot_width, "head": self.head_width,
        }


# ---------------------------------------------------------------- утилиты

def _max_pool(mask: np.ndarray, f: int) -> np.ndarray:
    """Уменьшение маски в f раз по обеим осям (максимум в блоке)."""
    h, w = mask.shape
    h2, w2 = h // f * f, w // f * f
    m = mask[:h2, :w2].reshape(h2 // f, f, w2 // f, f)
    return m.any(axis=(1, 3))


def _shift_rows_left(mask: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Сдвиг строки влево на off[y] (без интерполяции)."""
    h, w = mask.shape
    out = np.zeros_like(mask)
    for y in range(h):
        o = int(off[y])
        if o == 0:
            out[y] = mask[y]
        elif 0 < o < w:
            out[y, :w - o] = mask[y, o:]
        elif o < 0 and -o < w:
            out[y, -o:] = mask[y, :w + o]
    return out


def _run_width(mask: np.ndarray, y: int, x: int) -> int:
    """Ширина горизонтального отрезка через точку (y, x)."""
    h, w = mask.shape
    if not (0 <= y < h) or not (0 <= x < w):
        return 0
    row = mask[y]
    if not row[x]:
        return 0
    left = x
    while left > 0 and row[left - 1]:
        left -= 1
    right = x
    while right < w - 1 and row[right + 1]:
        right += 1
    return right - left + 1


def _max_width_near(mask: np.ndarray, y_from: int, y_to: int, x: int, half: int = 45) -> int:
    """Максимальная ширина отрезка, проходящего через x, в полосе строк."""
    lo, hi = max(0, x - half), min(mask.shape[1], x + half + 1)
    centre = x - lo
    best = 0
    for y in range(max(0, y_from), min(mask.shape[0], y_to)):
        idx = np.flatnonzero(mask[y, lo:hi])
        if idx.size == 0:
            continue
        start = prev = int(idx[0])
        for i in list(map(int, idx[1:])) + [-99]:
            if i != -99 and i - prev <= 1:
                prev = i
                continue
            if start - 2 <= centre <= prev + 2:
                best = max(best, prev - start + 1)
            if i == -99:
                break
            start = prev = i
    return best


# ---------------------------------------------------------------- основной детектор

def detect_trunks(
    img: Image.Image,
    *,
    dark: int = 150,
    sat: int = 55,
    color_sat: int = 70,
    min_length_frac: float = 0.18,
    min_ink_frac: float = 0.80,
    border_frac: float = 0.02,
    band: tuple[float, float] = (0.03, 0.98),
    max_slope: float = 0.05,
    n_slopes: int = 21,
    pool: int = 4,
    accum_min_frac: float = 0.18,
    max_gap: int = 8,
    dedup_px: int = 45,
    head_frac: tuple[float, float] = (0.0012, 0.014),
    foot_frac: tuple[float, float] = (0.0025, 0.022),
    max_candidates: int = 40,
) -> list[Trunk]:
    """Найти стволы скважин. Возвращает список, отсортированный по x."""
    ink = ink_mask(img, dark=dark, sat=sat)
    a = to_array(img)
    color = colored_mask(img, sat=color_sat, min_lum=30) & (luma(a) < 235)
    structural = ink | color
    h, w = ink.shape
    ylo, yhi = int(band[0] * h), int(band[1] * h)
    band_h = yhi - ylo

    # --- 1. мини-Hough на уменьшенной копии: наклон для каждой линии
    md = _max_pool(structural, pool)
    H, W = md.shape
    y_ref = H // 2
    ys_d = np.arange(H)
    rows_lo, rows_hi = ylo // pool, yhi // pool
    cands: list[tuple[float, float, int]] = []   # (score, slope, x_down)
    for slope in np.linspace(-max_slope, max_slope, n_slopes):
        shifted = _shift_rows_left(md, np.rint(slope * (ys_d - y_ref)).astype(np.int64))
        col = shifted[rows_lo:rows_hi, :].sum(axis=0)
        if col.size == 0:
            continue
        peaks = np.flatnonzero(col > accum_min_frac * (rows_hi - rows_lo))
        for x in peaks:
            cands.append((float(col[x]), float(slope), int(x)))

    cands.sort(key=lambda c: -c[0])
    picked: list[tuple[float, float, int]] = []
    for c in cands:
        if any(abs(c[2] - p[2]) < 6 for p in picked):
            continue
        picked.append(c)
        if len(picked) >= max_candidates:
            break

    # --- 2. точный замер на полном разрешении вдоль найденного наклона
    found: list[Trunk] = []
    ys = np.arange(ylo, yhi)
    for score, slope, x_down in picked:
        x_c = x_down * pool + pool // 2
        if x_c < border_frac * w or x_c > (1 - border_frac) * w:
            continue
        # уточняем наклон на полном разрешении: шаг мини-Hough слишком грубый,
        # ошибка 0,0025 даёт 2-3 px дрейфа на длинном стволе
        best = (0.0, -1, -1, 0.0, slope, x_c)
        # сначала уточняем абсциссу (мини-Hough даёт шаг pool px),
        # затем наклон (шаг мини-Hough слишком грубый для длинного ствола)
        for dx in range(-14, 15, 2):
            x_c2 = x_c + dx
            xs0 = np.clip(np.rint(x_c2 + slope * (ys - y_ref * pool)).astype(np.int64), 1, w - 2)
            cover = structural[ys, xs0] | structural[ys, xs0 - 1] | structural[ys, xs0 + 1]
            length, i0, i1 = 0, -1, -1
            for a, b in runs_with_gaps(cover, max_gap):
                if b - a > length:
                    length, i0, i1 = b - a, a, b
            if length <= 0:
                continue
            ink_count = float(ink[ys[i0:i1 + 1], xs0[i0:i1 + 1]].sum())
            if ink_count > best[0]:
                best = (ink_count, i0, i1, 0.0, slope, x_c2)
        ink_count, i0, i1, _, slope, x_c = best
        if i1 <= i0:
            continue
        for ds in np.linspace(-0.004, 0.004, 9):
            s0 = slope + ds
            xs0 = np.clip(np.rint(x_c + s0 * (ys - y_ref * pool)).astype(np.int64), 1, w - 2)
            cover = structural[ys, xs0] | structural[ys, xs0 - 1] | structural[ys, xs0 + 1]
            length, a0, b0 = 0, -1, -1
            for a, b in runs_with_gaps(cover, max_gap):
                if b - a > length:
                    length, a0, b0 = b - a, a, b
            if length <= 0:
                continue
            # качество меряем числом ЧЁРНЫХ чернил на линии: так «залипший»
            # на подписи длинный отрезок не побеждает чистый ствол
            ink_count = float(ink[ys[a0:b0 + 1], xs0[a0:b0 + 1]].sum())
            if ink_count > best[0]:
                best = (ink_count, a0, b0, 0.0, s0, x_c)
        ink_count, i0, i1, _, slope, x_c = best
        length = i1 - i0
        if length <= 0 or length < min_length_frac * h:
            continue
        xs = np.clip(np.rint(x_c + slope * (ys - y_ref * pool)).astype(np.int64), 1, w - 2)
        top, bottom = int(ys[i0]), int(ys[i1])
        seg = slice(i0, i1 + 1)
        ink_frac = float(ink[ys[seg], xs[seg]].mean())
        if ink_frac < min_ink_frac:
            continue
        x_top, x_bot = int(xs[i0]), int(xs[i1])
        foot = max(_run_width(ink, y, x_bot)
                   for y in range(max(0, bottom - 1), min(h, bottom + 2)))
        head = _max_width_near(ink, top - 3, top + 30, x_top, half=45)
        # основание треугольника устья — фактическая отметка устья
        if head and 6 <= head <= 90:
            for yy in range(top, min(h, top + 34)):
                if _run_width(ink, yy, int(xs[yy - ylo])) >= max(6, head - 2):
                    top = yy
                    x_top = int(xs[yy - ylo])
                    break
        t = Trunk(x=x_top, top=top, bottom=bottom, length=bottom - top,
                  slope=slope, ink_frac=ink_frac, foot_width=foot, head_width=head)
        ok_head = head_frac[0] * w <= t.head_width <= head_frac[1] * w
        ok_foot = foot_frac[0] * w <= t.foot_width <= foot_frac[1] * w
        # у настоящей скважины есть И треугольник устья, И подошва забоя;
        # линии штампа и размерные линии обычно имеют только одно из двух
        if not (ok_head and ok_foot):
            continue
        found.append(t)

    found.sort(key=lambda t: t.x)
    dedup: list[Trunk] = []
    for t in found:
        if dedup and abs(t.x - dedup[-1].x) < dedup_px:
            if t.score > dedup[-1].score:
                dedup[-1] = t
            continue
        dedup.append(t)
    return dedup

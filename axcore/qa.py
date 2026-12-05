"""Отрисовка оверлеев для визуальной проверки результата.

Накладывает на лист найденные стволы, устья, забои и (если известен масштаб)
подписывает вычисленную глубину — чтобы человек мог глазами сверить разметку
с чертежом за пару секунд.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

__all__ = ["draw_trunks", "load_font"]

_COLORS = [(220, 30, 30), (30, 90, 220), (0, 150, 90), (200, 120, 0), (150, 30, 180)]


def load_font(size: int = 28) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Шрифт с кириллицей из системных, иначе встроенный."""
    for name in ("arial.ttf", "tahoma.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_trunks(
    img: Image.Image,
    trunks,
    *,
    scale_m_per_px: float | None = None,
    labels: list[str] | None = None,
    out_path: str | Path | None = None,
    font_size: int = 30,
) -> Image.Image:
    """Нарисовать найденные стволы. Возвращает новое изображение."""
    canvas = img.copy()
    d = ImageDraw.Draw(canvas)
    font = load_font(font_size)

    for i, t in enumerate(trunks):
        color = _COLORS[i % len(_COLORS)]
        x_top, x_bot = t.x_at(t.top), t.x_at(t.bottom)
        d.line([(x_top, t.top), (x_bot, t.bottom)], fill=color, width=max(3, img.width // 1200))
        # устье
        r = max(10, img.width // 250)
        d.ellipse([x_top - r, t.top - r, x_top + r, t.top + r], outline=color, width=3)
        # забой
        d.line([(x_bot - r * 2, t.bottom), (x_bot + r * 2, t.bottom)], fill=color, width=4)
        # подпись
        if labels and i < len(labels):
            text = labels[i]
        elif scale_m_per_px:
            text = f"{t.length * scale_m_per_px:.1f} м"
        else:
            text = f"{t.length} px"
        tx, ty = x_top + r + 6, t.top - font_size
        d.rectangle([tx - 4, ty - 4, tx + 11 * len(text), ty + font_size + 6],
                    fill=(255, 255, 255), outline=color)
        d.text((tx, ty), text, fill=color, font=font)

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path)
    return canvas

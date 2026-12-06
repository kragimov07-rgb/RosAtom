"""Глубины, положение на оси и абсолютные отметки границ оруднения."""

import math
from dataclasses import dataclass

from section_calibration import absolute_elevation_at, is_near_vertical, vertical_scale


ORE_CATEGORIES = ("<0.01", ">=0.01")
ORE_COLORS = {">=0.01": "#b72e44", "<0.01": "#18794c", None: "#9b650b"}
ORE_LABELS = {">=0.01": "≥ 0,01 %", "<0.01": "< 0,01 %", None: "На сверку"}


@dataclass(frozen=True)
class OreInterval:
    top_depth_m: float
    bottom_depth_m: float
    top_elevation_m: float | None
    bottom_elevation_m: float | None
    top_y_px: float | None
    bottom_y_px: float | None
    category: str | None
    source: str | None
    review_issue: str | None
    entry: dict


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def iter_ore_intervals(well, profile_scale=None):
    """Вернуть все записи в порядке проекта, сохраняя исходные глубины от устья."""
    for entry in well.get("ore_intervals") or ():
        category = entry.get("category")
        if category is not None and category not in ORE_CATEGORIES:
            raise ValueError("Категория оруднения должна быть <0.01, >=0.01 или null.")
        top, bottom = entry.get("top_depth_m"), entry.get("bottom_depth_m")
        if not (_finite(top) and _finite(bottom) and 0 <= top < bottom):
            raise ValueError("Границы оруднения должны идти сверху вниз и иметь положительную мощность.")
        source = entry.get("source")
        head = well.get("elevation_m")
        total = well.get("depth_m")
        scale = vertical_scale(well, profile_scale)
        mouth = well.get("mouth_px")
        end = well.get("bottom_px")
        # У цветного контура глубины получены по вертикальному масштабу разреза.
        # В печатной подписи наклонной скважины они отсчитаны вдоль ствола.
        vertical_depth = (is_near_vertical(well) or entry.get("depth_reference") == "vertical"
                          or (source or "").startswith("Цветной контур"))
        top_y = bottom_y = top_z = bottom_z = None
        if vertical_depth:
            if _finite(head):
                top_z, bottom_z = round(head-top, 4), round(head-bottom, 4)
            if mouth and _finite(scale) and scale > 0:
                top_y, bottom_y = mouth[1]+top/scale, mouth[1]+bottom/scale
        elif mouth and end and end[1] > mouth[1] and _finite(total) and total > 0:
            px_per_m = (end[1]-mouth[1])/total
            top_y, bottom_y = mouth[1]+top*px_per_m, mouth[1]+bottom*px_per_m
            top_z = absolute_elevation_at(well, top_y, profile_scale)
            bottom_z = absolute_elevation_at(well, bottom_y, profile_scale)
        yield OreInterval(top, bottom, top_z, bottom_z, top_y, bottom_y, category, source,
                          entry.get("review_issue"), entry)

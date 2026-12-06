"""Абсолютная отметка подземных вод по графическому пересечению или подписи."""

from dataclasses import dataclass
import math

from section_calibration import vertical_scale


@dataclass(frozen=True)
class WaterLevel:
    elevation_m: float | None
    depth_m: float | None
    source: str
    status: str
    point_px: tuple[float, float] | None


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _point_on_well(well, observed):
    """Проверить привязку сохранённого пересечения к текущей оси ствола."""
    if observed.get("status") not in ("manual", "detected"):
        return None
    mouth, bottom, point = well.get("mouth_px"), well.get("bottom_px"), observed.get("point_px")
    if not all(isinstance(p, (list, tuple)) and len(p) == 2 and all(map(_finite, p))
               for p in (mouth, bottom, point)):
        return None
    if "geometry_px" in observed and observed["geometry_px"] != [*mouth, *bottom]:
        return None
    x, y = point
    height = bottom[1] - mouth[1]
    if height <= 0 or y < mouth[1] or y > bottom[1]:
        return None
    axis_x = mouth[0] + (bottom[0] - mouth[0]) * (y - mouth[1]) / height
    return (x, y) if abs(x - axis_x) <= 2 else None


def _linked_label(reading, stored):
    if "стрелк" not in (reading.get("method") or "").casefold():
        return False
    try:
        return float(str(reading.get("normalized", stored)).replace(",", ".")) == stored
    except ValueError:
        return False


def resolve_water_level(well, profile_scale=None):
    """Пересчитать результат по действующей калибровке без изменения проекта."""
    observed = well.get("groundwater") or {}
    point = _point_on_well(well, observed)
    scale = vertical_scale(well, profile_scale)
    graphic_depth = None
    if point is not None and _finite(scale) and scale > 0:
        graphic_depth = (point[1] - well["mouth_px"][1]) * scale

    head = well.get("elevation_m")
    stored = well.get("water_depth_m")
    if not _finite(stored) or stored < 0:
        stored = None
    manual_depth = stored is not None and well.get("water_depth_reviewed", well.get("labels_reviewed", False))
    manual_point = point is not None and observed.get("status") == "manual"
    reading = (well.get("ocr_evidence") or {}).get("water_depth_m") or {}
    observed_label = (observed.get("label") or {}).get("depth_m")
    if point is None or not _finite(observed_label) or observed_label < 0:
        observed_label = None
    total_depth = well.get("depth_m")
    known_depth = _finite(total_depth) and total_depth > 0
    if known_depth and observed_label is not None and observed_label > total_depth:
        observed_label = None
    linked_depth = (stored is not None and (not known_depth or stored <= total_depth)
                    and _linked_label(reading, stored))
    label_depth = observed_label
    if label_depth is None and point is not None and linked_depth:
        label_depth = stored
    marker = observed.get("kind") == "marker"
    scan_status = observed.get("status")
    can_use_stored = scan_status != "ambiguous" and (scan_status != "not_found" or linked_depth)
    use_label = label_depth is not None and (marker or graphic_depth is None)
    if manual_point and graphic_depth is not None:
        depth = graphic_depth
        source, status = "Точка уровня воды, указанная пользователем", "Проверено пользователем"
    elif manual_depth:
        depth = stored
        source, status = "Глубина до воды, проверенная пользователем", "Проверено пользователем"
    elif use_label:
        depth = label_depth
        source, status = "Подпись глубины у голубого указателя", "Распознана подпись у обозначения воды"
    elif point is not None:
        depth = graphic_depth
        source = "Голубой указатель уровня воды" if marker else "Пересечение голубой линии со стволом"
        status = "Снято с рисунка" if depth is not None else "Уровень воды не рассчитан"
    elif stored is not None and can_use_stored and (not known_depth or stored <= total_depth):
        depth = stored
        if reading or (well.get("ocr_text") or {}).get("water_depth_m") is not None:
            source, status = "Распознанная подпись глубины до воды", "Сверить подпись на чертеже"
        else:
            source, status = "Глубина до воды из проекта", "Сверить сохранённую глубину"
    else:
        depth, source, status = None, "Нет измерения", "Уровень воды не определён"
    height = round(head-depth, 4) if _finite(head) and depth is not None else None

    issues = []
    if observed.get("status") == "ambiguous":
        issues.append(observed.get("reason") or "Графическое обозначение неоднозначно")
    elif observed.get("status") == "not_found" and stored is not None and depth is None:
        issues.append("Исходная глубина не подтверждена обозначением воды")
    elif observed.get("status") == "not_found" and observed.get("reason"):
        issues.append(observed["reason"])
    elif observed.get("status") in ("manual", "detected") and point is None:
        issues.append("Пересечение требует сверки с текущим положением ствола")
    comparisons = [value for value in (stored, observed_label) if value is not None]
    if graphic_depth is not None and any(abs(graphic_depth-value) > max(.25, 2*scale) for value in comparisons):
        issues.append("Глубина по рисунку расходится с указанной глубиной до воды. Требуется сверка")
    if observed_label is not None and stored is not None and abs(observed_label-stored) > .01:
        issues.append("Подпись у указателя отличается от сохранённой глубины до воды")
    if point is not None and graphic_depth is None:
        issues.append("Не задан вертикальный масштаб для графической отметки")
    if (depth is not None or point is not None) and not _finite(head):
        issues.append("Нет абсолютной отметки устья")
    if issues:
        status += ". " + ". ".join(issues)
    return WaterLevel(height, round(depth,4) if depth is not None else None, source, status, point)

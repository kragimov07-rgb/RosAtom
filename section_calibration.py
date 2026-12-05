"""Подстановка вертикального масштаба по согласованным стволам того же профиля."""

import math
from collections import Counter


SOURCE = "По глубинам соседних скважин одного профиля"
ELEVATION_TOLERANCE_M = 0.25


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _geometry(well):
    mouth = well.get("mouth_px")
    bottom = well.get("bottom_px")
    if not all(isinstance(point, (list, tuple)) and len(point) == 2 for point in (mouth, bottom)):
        return None
    if not all(_finite(value) for value in (*mouth, *bottom)):
        return None
    height = bottom[1] - mouth[1]
    return (height, abs(bottom[0] - mouth[0])) if height > 0 else None


def apply_profile_calibration(wells):
    """Заполнить резервный масштаб без подмены подписанной глубины или отметки устья."""
    references = []
    numbers = Counter(str(well.get("number") or "").strip() for well in wells)
    for well in wells:
        well.pop("scale_calibration", None)
        depth = well.get("depth_m")
        number = str(well.get("number") or "").strip()
        geometry = _geometry(well)
        if not number or numbers[number] != 1 or not geometry or not _finite(depth) or depth <= 0:
            continue
        height, offset = geometry
        # Подписанная длина наклонного ствола может отличаться от вертикальной глубины.
        if offset <= height * 0.1:
            references.append((number, height, depth, well["mouth_px"][0]))

    if len(references) < 2:
        return
    # Повторный контур возле той же оси не служит независимой опорой.
    ordered = sorted(references, key=lambda row: row[3])
    if any(right[3] - left[3] <= 0.05 * min(left[1], right[1]) for left, right in zip(ordered, ordered[1:])):
        return
    rates = [depth / height for _, height, depth, _ in references]
    spread = max(rates) - min(rates)
    if spread > 0.02 * min(rates):
        return
    # Подгонка через начало координат уменьшает влияние округления концов коротких стволов.
    scale = sum(height * depth for _, height, depth, _ in references) / sum(
        height * height for _, height, _, _ in references
    )
    max_deviation = max(abs(rate - scale) for rate in rates)
    for well in wells:
        geometry = _geometry(well)
        if well.get("depth_m") is not None or not _finite(well.get("elevation_m")) or not geometry:
            continue
        if geometry[0] * max_deviation > ELEVATION_TOLERANCE_M:
            continue
        well["scale_calibration"] = {
            "m_per_px": scale,
            "source": SOURCE,
            "reference_wells": [row[0] for row in ordered],
            "reference_m_per_px": [depth / height for _, height, depth, _ in ordered],
        }

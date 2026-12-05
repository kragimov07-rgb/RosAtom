"""Наложенные интервалы на стволе. Имена относятся к легенде конкретного листа."""

from section_geochemistry import geochemical_intervals
from section_tectonics import BRECCIA, CATACLASIS, detect_tectonics


_SEAMS = ("Тектонический шов или трещина (установленные)",
          "Тектонический шов или трещина (предполагаемые)")
_SLIP = ("Зеркала скольжения", "Глинка трения")
_BELTS = ("Зона интенсивной мелкой трещиноватости", CATACLASIS, BRECCIA)
_COMBINED = "Участок интенсивного катаклаза и дробления пород"
_NAMES = {
    "appendix17": (*_SEAMS, *_BELTS, *_SLIP),
    "appendix23": (*_SEAMS, *_BELTS, *_SLIP),
    "appendix22": (*_SEAMS, "Зона интенсивной трещиноватости", CATACLASIS, BRECCIA, "Зона милонитизации"),
    "appendix30": _SEAMS,
    "appendix9": ("Тектонический шов (предполагаемый)", "Участок интенсивной трещиноватости", *_SLIP),
    "appendix10": ("Тектонический шов (предполагаемый)", "Участок интенсивной трещиноватости", _COMBINED, *_SLIP),
    "appendix13": (*_SEAMS, "Участок интенсивной трещиноватости", _COMBINED, *_SLIP),
}


def tectonic_names(legend):
    return list(_NAMES.get(legend, ()))


def overlays_for_well(image, well, legend):
    """Ручной интервал сохраняет приоритет при повторном разборе того же обозначения."""
    manual = [row for row in well.get("overlays", []) if row.get("manual")]
    automatic = detect_tectonics(image, well, legend) + geochemical_intervals(image, well, legend)
    def agreement(reference, detected):
        if reference["kind"] != detected["kind"] or reference["name"] != detected["name"]:
            return None
        top, bottom = reference["top_y_px"], reference["bottom_y_px"]
        start, end = detected["top_y_px"], detected["bottom_y_px"]
        extent = max(bottom,end)-min(top,start)
        overlap = min(bottom,end)-max(top,start)
        distance = abs(top-start)+abs(bottom-end)
        if top==bottom and start==end:
            # Одна точка может округлиться в соседний пиксель при повторном распознавании.
            return (1.,-distance) if abs(top-start)<=1 else None
        if overlap>0 or (overlap==0 and (top==bottom or start==end)):
            return (overlap/extent,-distance)
        return None

    replaced = set()
    # Сначала сопоставляем сохранённый исходник исправленной записи. Он
    # остаётся тем же после повторной смены её названия или границ.
    for edit in sorted(manual, key=lambda row: "replaces_detection" not in row):
        references = (edit["replaces_detection"],edit) if "replaces_detection" in edit else (edit,)
        for reference in references:
            matches = []
            for index, row in enumerate(automatic):
                if index not in replaced:
                    score = agreement(reference,row)
                    if score is not None:
                        matches.append((score,index))
            if matches:
                replaced.add(max(matches,key=lambda pair:pair[0])[1])
                break
    rows = manual + [row for index,row in enumerate(automatic) if index not in replaced]
    return sorted(rows, key=lambda row: (row["top_y_px"], row["bottom_y_px"], row["kind"]))

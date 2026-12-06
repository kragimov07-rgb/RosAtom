"""Обновление автоматических рудных интервалов в проектах, созданных до разбора целых линз."""

from section_calibration import vertical_scale
from section_intervals import parse_interval, reconcile_intervals
from section_ore_contours import ore_contours


CONTOUR_REVISION = 2
CONTOUR_LEGENDS = {"appendix10", "appendix23"}


def _automatic(row):
    source = row.get("source") or ""
    return not row.get("manual") and source.startswith(
        ("Цветной контур", "Подпись под стволом", "Границы по подписи", "Содержание в подписи"))


def _same_measurement(first, second):
    # При ручном редактировании исходная выноска остаётся в проекте.
    if first.get("label_px") and second.get("label_px"):
        return (first["label_px"] == second["label_px"] or
                first.get("label_text") and first["label_text"] == second.get("label_text"))
    a, b = first["top_depth_m"], first["bottom_depth_m"]
    c, d = second["top_depth_m"], second["bottom_depth_m"]
    overlap = min(b, d) - max(a, c)
    return overlap > 0 and overlap >= .5 * min(b-a, d-c)


def replace_automatic_ore(well, detected, *, keep_unmatched=False):
    previous = well.get("ore_intervals", ())
    retained = [row for row in previous if not _automatic(row)]
    fresh = [row for row in detected if not any(_same_measurement(item, row) for item in retained)]
    if keep_unmatched:
        # Кнопка добавления подсказок может получить меньше подписей при повторном OCR.
        for old in previous:
            if not _automatic(old):
                continue
            matches = [row for row in fresh if _same_measurement(old, row)]
            if not matches:
                retained.append(old)
            elif old.get("label_text") and not any(row.get("label_text") for row in matches):
                retained.append(old)
                fresh = [row for row in fresh if row not in matches]
    well["ore_intervals"] = sorted(retained + fresh, key=lambda row: (row["top_depth_m"], row["bottom_depth_m"]))
    well["ore_contour_revision"] = CONTOUR_REVISION


def _outdated(well):
    return (well.get("ore_contour_revision", 0) < CONTOUR_REVISION
            and any(_automatic(row) for row in well.get("ore_intervals", ())))


def needs_ore_upgrade(project):
    return project.get("legend") in CONTOUR_LEGENDS and any(
        _outdated(well) for profile in project["profiles"] for well in profile["wells"])


def upgrade_ore_contours(project, image):
    legend = project.get("legend")
    if legend not in CONTOUR_LEGENDS or image is None:
        return False
    changed = False
    for profile in project["profiles"]:
        scale = profile.get("vertical_m_per_px")
        for well in profile["wells"]:
            if not _outdated(well) or not vertical_scale(well, scale):
                continue
            old = [row for row in well["ore_intervals"] if _automatic(row)]
            labels = []
            for row in old:
                if row.get("label_text"):
                    label = parse_interval(row["label_text"])
                    if label is None:
                        # Авторский или нестандартный формат нельзя перезаписать по догадке.
                        break
                    if row.get("label_px"):
                        label["label_px"] = row["label_px"]
                    labels.append(label)
                elif not row["source"].startswith("Цветной контур"):
                    break
            else:
                contours = ore_contours(image, well, scale, legend)
                # При открытии обновляем прежние отметки. Удалённые пользователем
                # интервалы в других частях ствола не появляются заново.
                contours = [row for row in contours if any(_same_measurement(item, row) for item in old)]
                measured = reconcile_intervals(labels, contours, vertical_scale(well, scale), legend=legend)
                replace_automatic_ore(well, measured)
                changed = True
    return changed

"""Convert raster annotations to elevations and export the case workbook."""

import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from openpyxl import load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from section_calibration import absolute_elevation_at, own_vertical_scale, vertical_scale
from openpyxl.worksheet.hyperlink import Hyperlink


ORE_CATEGORIES = ("<0.01", ">=0.01")
OVERLAY_TYPES = {"tectonic": "Тектоническое нарушение", "geochemical": "Геохимический тип осадков"}
OVERLAY_SHEET = "Наложенные интервалы"
TEMPLATE = Path(__file__).with_name("Разрез_1.xlsx")
EXPORT_TEMPLATE = Path(__file__).with_name("templates") / "section.xlsx"


def numeric(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field}: требуется конечное число.")
    return value


def point(value, field):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{field}: укажите точку [x, y].")
    return tuple(numeric(component, field) for component in value)


def set_cells(sheet, row, values, start=1):
    for column, value in enumerate(values, start):
        cell = sheet.cell(row, column)
        cell.value = value
        if isinstance(value, str) and cell.data_type == "f":
            cell.data_type = "s"


def write_rows(workbook, name, headers, rows):
    sheet = workbook.create_sheet(name)
    set_cells(sheet, 1, headers)
    for row, values in enumerate(rows, 2):
        set_cells(sheet, row, values)
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions


def measure_well(well, profile_scale):
    value = well["number"]
    number = str(value).strip() if value is not None else ""
    if not number:
        raise ValueError("Укажите номер скважины.")
    mouth_x, mouth_y = point(well["mouth_px"], "Устье")
    bottom_x, bottom_y = point(well["bottom_px"], "Забой")
    height = bottom_y - mouth_y
    if height <= 0:
        raise ValueError(f"Скважина {number}: забой должен быть ниже устья.")
    elevation = well.get("elevation_m")
    if elevation is not None:
        numeric(elevation, "Отметка устья")
    depth = well.get("depth_m")
    water_depth = well.get("water_depth_m")
    if depth is not None and numeric(depth, "Глубина скважины") <= 0:
        raise ValueError(f"Скважина {number}: глубина должна быть положительной.")
    if water_depth is not None and numeric(water_depth, "Глубина до воды") < 0:
        raise ValueError(f"Скважина {number}: глубина до воды должна быть неотрицательной.")

    scale = vertical_scale(well, profile_scale)
    if scale is not None and numeric(scale, "Вертикальный масштаб") <= 0:
        raise ValueError(f"Скважина {number}: масштаб должен быть положительным.")
    water = None if water_depth is None or elevation is None else elevation - water_depth
    layers = []
    previous_y = mouth_y
    for contact in sorted(well.get("contacts", []), key=lambda contact: numeric(contact["y"], "Подошва")):
        y = contact["y"]
        if not previous_y < y <= bottom_y:
            raise ValueError(f"Скважина {number}: подошвы должны идти сверху вниз по стволу без повторов.")
        x = mouth_x + (bottom_x - mouth_x) * (y - mouth_y) / height
        value = absolute_elevation_at(well, y, profile_scale)
        layers.append((value, contact.get("lithology") or None, x, y))
        previous_y = y
    return number, elevation, water, depth, water_depth, scale, layers


def ore_rows(well):
    for interval in well.get("ore_intervals", []):
        category = interval.get("category")
        if category is not None and category not in ORE_CATEGORIES:
            raise ValueError("Категория оруднения должна быть <0.01, >=0.01 или null.")
        upper = numeric(interval["top_depth_m"], "Глубина кровли")
        lower = numeric(interval["bottom_depth_m"], "Глубина подошвы")
        if not 0 <= upper < lower:
            raise ValueError("Границы оруднения должны идти сверху вниз и иметь положительную мощность.")
        yield category, upper, lower, interval.get("source")


def measure_overlays(well, layers, scale):
    """Сохранить собственные границы признака и привязать его ко всем пересечённым слоям."""
    mouth_y, bottom_y = well["mouth_px"][1], well["bottom_px"][1]
    layer_names = [{kind: [] for kind in OVERLAY_TYPES} for _ in layers]
    rows = []
    for entry in sorted(well.get("overlays", []), key=lambda o: numeric(o.get("top_y_px"), "Кровля признака")):
        top = entry["top_y_px"]
        end = numeric(entry.get("bottom_y_px"), "Подошва признака")
        kind, name = entry.get("kind"), entry.get("name")
        if kind not in OVERLAY_TYPES or not isinstance(name, str) or not name.strip():
            raise ValueError(f"Скважина {well['number']}: требуется тип и название наложенного обозначения.")
        if not mouth_y <= top <= end <= bottom_y:
            raise ValueError(f"Скважина {well['number']}: границы «{name}» должны лежать между устьем и забоем.")
        hosts = []
        previous = mouth_y
        for index, (_, rock, _, floor) in enumerate(layers):
            intersects = top < floor and previous < end
            if top == end:
                intersects = previous <= top <= floor
            if intersects:
                hosts.append(f"{index+1}. {rock or 'Порода не определена'}")
                names = layer_names[index][kind]
                if name not in names:
                    names.append(name)
            previous = floor
        if not hosts or end > previous:
            hosts.append("Порода не определена")
        depths = [round((y-mouth_y)*scale, 4) if scale is not None else None for y in (top, end)]
        heights = [absolute_elevation_at(well, y, scale) for y in (top, end)]
        status = "Требуется сверка" if entry.get("review", True) else "Автоматическая интерпретация"
        if entry.get("manual") and not entry.get("review"):
            status = "Проверено пользователем"
        rows.append((OVERLAY_TYPES[kind], name, "Пересечение" if top == end else "Интервал",
                     "\n".join(hosts), *depths, *heights, top, end, entry.get("source"),
                     status,
                     entry.get("review_reason"), entry.get("color_hex"), entry.get("legend_color_hex")))
    return rows, layer_names


def write_overlay_sheet(workbook, rows):
    headers = ("Строка XLSX", "Профиль", "Скважина", "Тип", "Название по легенде", "Вид записи",
               "Слои и вмещающие породы", "Вертикальная глубина кровли, м", "Вертикальная глубина подошвы, м",
               "Отметка кровли, м", "Отметка подошвы, м", "Кровля Y, px", "Подошва Y, px", "Источник",
               "Статус", "Что проверить", "Цвет на рисунке, RGB", "Цвет в легенде, RGB")
    write_rows(workbook, OVERLAY_SHEET, headers, rows)
    sheet = workbook[OVERLAY_SHEET]
    sheet.freeze_panes = "D2"
    widths = (13, 17, 15, 26, 40, 16, 46, 19, 19, 17, 17, 14, 14, 48, 25, 42, 18, 18)
    for i, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(i)].width = width
    for cell in sheet[1]:
        cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="244758")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    sheet.row_dimensions[1].height = 42
    for cells in sheet.iter_rows(min_row=2, max_row=len(rows)+1):
        for column in (3, 4, 6, 13, 14, 15):
            cells[column].alignment = Alignment(wrap_text=True, vertical="top")
        for cell in cells[-2:]:
            color = str(cell.value or "").lstrip("#").upper()
            if len(color) == 6 and all(char in "0123456789ABCDEF" for char in color):
                cell.fill = PatternFill("solid", fgColor="FF"+color)
                red, green, blue = bytes.fromhex(color)
                cell.font = Font(name="Calibri", color="FFFFFF" if .21*red+.72*green+.07*blue < 128 else "000000")


def export_workbook(project, output, template=EXPORT_TEMPLATE, *, project_file=None):
    if Path(output).suffix.lower() != ".xlsx":
        raise ValueError("Укажите выходной файл с расширением .xlsx.")
    if Path(output).resolve() in (Path(template).resolve(),TEMPLATE.resolve()):
        raise ValueError("Выходной файл должен отличаться от шаблона.")
    from section_geology import uses_retired_catalog, migrate_sample_project
    if uses_retired_catalog(project):
        from copy import deepcopy
        from section_source import PDF_MAX_DIM, read_sheet, source_path
        path = source_path(project_file or Path.cwd()/"project.json",project)
        if not path.is_file():
            raise ValueError("Для обновления старых автоматических названий требуется исходный чертёж.")
        image = read_sheet(path,project.get("pdf_page"),project.get("pdf_max_dim",PDF_MAX_DIM))
        if list(image.shape[1::-1]) != project["image_size_px"]:
            raise ValueError("Размер чертежа не совпадает с сохранённой разметкой.")
        project = deepcopy(project)
        migrate_sample_project(project,image)
    workbook = load_workbook(template)
    main = workbook.active
    main.delete_rows(2, main.max_row - 1)
    all_layers, all_ore, audit = [], [], []
    all_overlays, overlay_names = [], []
    overlays_checked = False
    hatch_columns = ("Кандидат по легенде", "Сходство, 0–1", "Альтернатива по легенде", "Сходство альтернативы, 0–1")
    has_hatch_evidence = False
    has_model_votes = False
    detail_links = []
    bottom_notes = []
    row = 2
    for profile in project["profiles"]:
        scale = profile.get("vertical_m_per_px")
        if scale is not None and numeric(scale, "Масштаб") <= 0:
            raise ValueError("Вертикальный масштаб должен быть положительным.")
        profile_name = str(profile["name"])
        for well in profile["wells"]:
            number, elevation, water, depth, water_depth, used_scale, layers = measure_well(well, scale)
            overlays_checked |= "overlays" in well
            entries, names = measure_overlays(well, layers, used_scale)
            overlay_names.extend(names)
            if entries:
                first = len(all_overlays)+2
                all_overlays.extend((row, profile_name, number, *entry) for entry in entries)
                detail_links.append((row, 2, OVERLAY_SHEET, first, len(all_overlays)+1))
            intervals = list(ore_rows(well))
            matching = [(upper, lower) for category, upper, lower, _ in intervals if category == ">=0.01"]
            template_number = int(number) if number.isascii() and number.isdigit() and not number.startswith("0") and len(number) <= 15 else number
            set_cells(main, row, (template_number, elevation, water))
            contacts = sorted(well.get("contacts", []), key=lambda contact: contact["y"])
            for layer, (value, lithology, x, y) in enumerate(layers, 1):
                if layer <= 18:
                    set_cells(main, row, (value, lithology), 2 * layer + 2)
                contact = contacts[layer-1]
                layer_values = (row, profile_name, number, layer, value, lithology, round(x, 2), y,
                                contact.get("source", well.get("interpretation")))
                if contact.get("hatch_match"):
                    has_hatch_evidence = True
                    match = contact["hatch_match"]
                    has_model_votes |= match["method"] == "synthetic"
                    layer_values += (match["candidate"], match["score"], match["alternative"], match["alternative_score"])
                all_layers.append(layer_values)
            if len(matching) == 1:
                set_cells(main, row, matching[0], 40)
            for (category, upper, lower, source), entry in zip(intervals, well.get("ore_intervals", [])):
                details = ("label_text", "thickness_m", "grade_percent", "metal_thickness", "contour_category",
                           "contour_top_m", "contour_bottom_m", "review_issue")
                all_ore.append((row, profile_name, number, category, upper, lower, source, *(entry.get(k) for k in details)))
            missing = [field for field, value in (("отметка устья", elevation), ("глубина забоя", depth),
                                                  ("глубина до воды", water_depth), ("вертикальный масштаб", used_scale))
                       if value is None]
            scale_source = None
            scale_references = None
            if well.get("geometry_reviewed"):
                bottom_note = "Положение забоя указано пользователем."
            elif well.get("bottom_tick_px") == well["bottom_px"]:
                bottom_note = "Ствол прослежен до поперечной засечки забоя."
            else:
                bottom_note = "Положение забоя требует сверки с поперечной засечкой на чертеже."
            if own_vertical_scale(well) is not None:
                scale_source = "Глубина забоя / разность Y забоя и устья. " + bottom_note
            elif scale is not None:
                scale_source = "Заданный масштаб профиля"
            elif used_scale is not None:
                calibration = well["scale_calibration"]
                scale_source = calibration["source"]
                if "reference_z_m" in calibration:
                    scale_source += f' ({calibration["reference_z_m"]:g} м, OCR «{calibration["reference_label"]}»)'
                scale_references = ", ".join(map(str, calibration["reference_wells"]))
            bottom_notes.append((row, bottom_note))
            audit.append((
                row, profile_name, number, depth, water_depth, used_scale, len(layers),
                "уточнить" if any(category is None for category, *_ in intervals) else None,
                "см. лист «Оруднение»" if len(matching) > 1 else None,
                *well["mouth_px"], *well["bottom_px"],
                absolute_elevation_at(well, well["bottom_px"][1], scale),
                well.get("interpretation"), ", ".join(missing) or None,
                *[well.get("ocr_text", {}).get(key) for key in ("number","elevation_m","depth_m","water_depth_m")],
                "проверены" if well.get("labels_reviewed") else None,
                scale_source, scale_references,
            ))
            if len(layers) > 18:
                first_extra = 2 + len(all_layers) - len(layers) + 18
                detail_links.append((row, 0, "Слои", first_extra, 1 + len(all_layers)))
            if intervals:
                detail_links.append((row, 1, "Оруднение", 2 + len(all_ore) - len(intervals), 1 + len(all_ore)))
            row += 1
    if row == 2:
        raise ValueError("Добавьте хотя бы одну скважину перед выгрузкой.")
    if has_model_votes:
        hatch_columns = ("Кандидат по легенде", "Оценка кандидата, 0–1", "Альтернатива по легенде", "Оценка альтернативы, 0–1")
    layer_headers = (
        "Строка XLSX", "Профиль", "Скважина", "Слой", "Подошва, м", "Литология", "X, px", "Y, px", "Источник",
    ) + (hatch_columns if has_hatch_evidence else ())
    if overlays_checked:
        all_layers = [values + (None,) * (len(layer_headers)-len(values))
                      + tuple("\n".join(names[kind]) or None for kind in OVERLAY_TYPES)
                      for values, names in zip(all_layers, overlay_names, strict=True)]
        layer_headers += ("Тектонические нарушения", "Геохимические типы осадков")
    write_rows(workbook, "Слои", layer_headers, all_layers)
    workbook["Слои"]["E1"].comment = Comment(
        "Абсолютная отметка подошвы = отметка устья − (Y подошвы − Y устья) × масштаб, м/px. "
        "Координаты устья, забоя и источник масштаба каждой скважины приведены на листе «Проверка».",
        "Недра",
    )
    if overlays_checked:
        layer_sheet = workbook["Слои"]
        for col in (len(layer_headers)-1, len(layer_headers)):
            layer_sheet.column_dimensions[get_column_letter(col)].width = 38
    write_rows(workbook, "Оруднение", (
        "Строка XLSX", "Профиль", "Скважина", "Категория", "Глубина кровли, м", "Глубина подошвы, м", "Источник",
        "Исходная подпись", "Мощность по подписи, м", "Содержание, %", "Метропроцент, м·%",
        "Категория по контуру", "Кровля контура, м", "Подошва контура, м", "Что проверить",
    ), all_ore)
    write_rows(workbook, "Проверка", (
        "Строка XLSX", "Профиль", "Скважина", "Глубина, м", "Глубина до воды, м", "Масштаб, м/px",
        "Количество слоёв", "Неизвестная категория", "Несколько интервалов ≥ 0,01%",
        "Устье X, px", "Устье Y, px", "Забой X, px", "Забой Y, px", "Расчётная отметка забоя, м",
        "Источник интерпретации", "Пропущенные исходные данные",
        "Номер OCR", "Устье OCR", "Глубина забоя OCR", "Глубина до воды OCR", "Подписи после сверки",
        "Источник масштаба", "Опорные скважины",
    ), audit)
    review = workbook["Проверка"]
    review["F1"].comment = Comment(
        "По умолчанию используется глубина этой скважины. При отсутствии пригодной глубины "
        "используется заданный масштаб профиля или проверенная высотная опора. Источник указан в строке.",
        "Недра",
    )
    for well_row, note in bottom_notes:
        review.cell(well_row, 13).comment = Comment(note, "Недра")
    first_link_column = review.max_column + 1
    link_headers = ("Слои после 18-го", "Все интервалы оруднения")
    if overlays_checked:
        write_overlay_sheet(workbook, all_overlays)
        link_headers += ("Все наложенные интервалы",)
    set_cells(review, 1, link_headers, first_link_column)
    for link_row, offset, sheet, first, last in detail_links:
        cell = review.cell(link_row, first_link_column + offset)
        cell.value = f"{sheet} · {first}" if first == last else f"{sheet} · {first}–{last}"
        cell.hyperlink = Hyperlink(ref=cell.coordinate, location=f"'{sheet}'!A{first}")
        cell.style = "Hyperlink"
    review.auto_filter.ref = review.dimensions
    output = Path(output)
    with NamedTemporaryFile(dir=output.parent, suffix=".xlsx", delete=False) as stream:
        temp = Path(stream.name)
    try:
        workbook.save(temp)
        temp.replace(output)
    finally:
        workbook.close()
        temp.unlink(missing_ok=True)
    return row - 2

"""Convert raster annotations to elevations and export the case workbook."""

import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from openpyxl import load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from section_calibration import absolute_elevation_at, own_vertical_scale, vertical_scale
from section_ore import ORE_LABELS, iter_ore_intervals
from section_water_level import resolve_water_level
from openpyxl.worksheet.hyperlink import Hyperlink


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


def measure_well(well, profile_scale, *, water_level=None):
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
    if water_level is None:
        water_level = resolve_water_level(well, profile_scale)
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
    return number, elevation, water_level.elevation_m, depth, water_level.depth_m, scale, layers


def ore_rows(well):
    for interval in iter_ore_intervals(well):
        yield interval.category, interval.top_depth_m, interval.bottom_depth_m, interval.source


def _ore_link(cell, first):
    cell.hyperlink = Hyperlink(ref=cell.coordinate, location=f"'Оруднение'!A{first}",
                               tooltip="Перейти ко всем рудным интервалам этой скважины")
    cell.font = Font(name="Calibri", color="056783", underline="single")


def _boundary_pair(top, bottom):
    def metres(value):
        return f"{value:.4f}".rstrip("0").rstrip(".").replace(".", ",")
    return f"{metres(top)} – {metres(bottom)}"


def write_well_ore(main, row, intervals, first_detail):
    """Числовые ячейки шаблона содержат первый интервал каждой категории по глубине."""
    for category, column in ((">=0.01", 40), ("<0.01", 42)):
        first = next((o for o in intervals if o.category == category), None)
        if first:
            set_cells(main, row, (first.top_depth_m, first.bottom_depth_m), column)
    count = main.cell(row, 44, len(intervals))
    if not intervals:
        return
    _ore_link(main.cell(row, 1), first_detail)
    _ore_link(count, first_detail)
    depths, elevations = [], []
    for interval in intervals:
        depths.append(f"{_boundary_pair(interval.top_depth_m, interval.bottom_depth_m)} · {ORE_LABELS[interval.category]}")
        if interval.top_elevation_m is None:
            elevations.append("Нет высотной привязки")
        else:
            elevations.append(_boundary_pair(interval.top_elevation_m, interval.bottom_elevation_m))
    # В Excel высота строки ограничена 409 пунктами. Полная выборка всегда
    # доступна как числовые строки по ссылке, в том числе у длинных скважин.
    visible = 20
    for column, lines in ((45, depths), (46, elevations)):
        summary = lines if len(lines) <= visible else lines[:visible] + [f"Ещё {len(lines)-visible} · лист «Оруднение»"]
        cell = main.cell(row, column, "\n".join(summary))
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    main.row_dimensions[row].height = max(18, 15*min(len(intervals), visible+1)+4)


def format_ore_sheet(sheet):
    sheet.freeze_panes = "E2"
    widths = (13, 18, 15, 15, 18, 18, 48, 42, 18, 17, 18, 18, 18, 18, 54, 22, 22, 15, 15, 30, 48)
    for col, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(col)].width = width
    for cell in sheet[1]:
        cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="244758")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    sheet.row_dimensions[1].height = 42
    fills = {">=0.01":"F2CEC9", "<0.01":"D2E8DA", None:"FAE6B6"}
    for cells in sheet.iter_rows(min_row=2, max_row=sheet.max_row):
        cells[3].fill = PatternFill("solid", fgColor=fills[cells[3].value])
        for column in (7, 8, 15, 20, 21):
            cells[column-1].alignment = Alignment(wrap_text=True, vertical="center")
        for column in (5, 6, 16, 17):
            cells[column-1].number_format = "0.00##"


def catalog_selection(selection):
    return isinstance(selection, dict) and selection.get("method") == "hatch_catalog"


def collect_search_results(outcomes, first_row, identity, selection, search, entries, *, layers, candidates=()):
    """Keep a review note per measurement, or a status-only row if there were none."""
    catalog = selection.get("legend")
    legend = "Приложение " + catalog.removeprefix("appendix") if catalog else None
    basis = {
        "printed_legend_reference": "Номер легенды прочитан в ссылке на условные обозначения.",
        "hatches": "Легенда подобрана по штриховке.",
        "default": "Выбран резервный каталог. Материала для сравнения штриховок недостаточно.",
    }.get(selection.get("basis"), "Основание выбора легенды требует сверки.")
    if selection.get("basis") == "hatches" and (selection.get("color_evidence") or {}).get("used"):
        basis = "Легенда подобрана по штриховкам и цвету фона."
    confidence = {"low": "Низкая", "medium": "Средняя", "high": "Высокая"}.get(selection.get("confidence"),
                                                                              "Без оценки")
    status = (search or {}).get("status")
    reason = (search or {}).get("reason") or ""
    colors = {"red": "красный", "green": "зелёный"}
    positions = "\n".join(
        f"{c['top_y_px']:g} – {c['bottom_y_px']:g} px ({colors.get(c.get('color'), 'цвет не указан')})"
        for c in candidates)
    if not entries:
        message = reason or "Сведений для записи интервала недостаточно. Требуется сверка с чертежом."
        outcomes.append((None, identity, legend, status or "insufficient_evidence", message, basis, confidence, positions))
        return message
    for offset, entry in enumerate(entries):
        manual = entry.get("rock_reviewed") if layers else entry.get("manual")
        if manual or (entry.get("source") or "").startswith("Проверено пользователем"):
            note = "Проверено пользователем"
        elif layers:
            note = ("Название породы предварительное."
                    if entry.get("lithology") else "Порода требует сверки с условными обозначениями.")
        elif entry.get("label_text"):
            note = "Границы по подписи на чертеже. Значения категории по подобранной легенде требуют сверки."
        else:
            note = "Предварительная интерпретация по подобранной легенде. Проверьте обозначение оруднения."
        outcomes.append((first_row + offset, identity, legend, status or "detected",
                         " ".join(filter(None, (note, reason))), basis, confidence, ""))
    if positions:
        outcomes.append((None, identity, legend, "candidate_review",
                         "Цветовые пересечения требуют сверки по скану.", basis, confidence, positions))


def write_search_results(sheet, outcomes, record_type, source_col):
    if not outcomes:
        return
    start = sheet.max_column + 1
    set_cells(sheet, 1, ("Тип записи", "Код результата поиска", "Результат проверки", "Подобранная легенда",
                         "Основание выбора легенды", "Уверенность выбора легенды"), start)
    for col, width in enumerate((23, 24, 72, 24, 49, 25), start):
        sheet.column_dimensions[get_column_letter(col)].width = width
    # Existing rows (including profiles with a given legend) remain measurements.
    for row in range(2, sheet.max_row + 1):
        if sheet.cell(row, 1).value is not None:
            sheet.cell(row, start, record_type)
    if any(item[-1] for item in outcomes):
        sheet.cell(1, start + 6, "Неподтверждённые цветовые пересечения, Y от верха скана, px")
        sheet.column_dimensions[get_column_letter(start + 6)].width = 45
    for detail_row, identity, legend, status, message, basis, confidence, positions in outcomes:
        row = detail_row
        kind = record_type
        if row is None:
            row = sheet.max_row + 1
            kind = "Статус проверки"
            set_cells(sheet, row, identity)
            set_cells(sheet, row, (message,), source_col)
        set_cells(sheet, row, (kind, status, message, legend, basis, confidence), start)
        sheet.cell(row, start + 2).alignment = Alignment(wrap_text=True, vertical="top")
        sheet.cell(row, start + 4).alignment = Alignment(wrap_text=True, vertical="top")
        if positions:
            cell = sheet.cell(row, start + 6, positions)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    sheet.auto_filter.ref = sheet.dimensions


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
    from section_groundwater_profile import needs_profile_water, upgrade_project_water
    from section_ore_revision import needs_ore_upgrade, upgrade_ore_contours
    retired = uses_retired_catalog(project)
    refresh_ore = project.get("image") and needs_ore_upgrade(project)
    refresh_water = project_file is not None and project.get("image") and any(
        needs_profile_water(profile["wells"], profile.get("bounds_px"), project.get("legend"))
        for profile in project["profiles"]
    )
    if retired or refresh_water or refresh_ore:
        from copy import deepcopy
        from section_source import PDF_MAX_DIM, read_sheet, source_path
        path = source_path(project_file or Path.cwd()/"project.json",project)
        if path.is_file():
            image = read_sheet(path,project.get("pdf_page"),project.get("pdf_max_dim",PDF_MAX_DIM))
            if project.get("image_size_px") and list(image.shape[1::-1]) != project["image_size_px"]:
                raise ValueError("Размер чертежа не совпадает с сохранённой разметкой.")
            project = deepcopy(project)
            if retired:
                migrate_sample_project(project,image)
            upgrade_ore_contours(project,image)
            upgrade_project_water(project,image)
        elif retired:
            raise ValueError("Для обновления старых автоматических названий требуется исходный чертёж.")
    workbook = load_workbook(template)
    main = workbook.active
    main.delete_rows(2, main.max_row - 1)
    if main.freeze_panes is None:
        main.freeze_panes = "B2"
    set_cells(main, 1, (
        "Оруднение < 0,01 % · глубина кровли, м", "Оруднение < 0,01 % · глубина подошвы, м",
        "Отмечено рудных интервалов", "Все интервалы · глубины от устья (кровля – подошва), м",
        "Все интервалы · абсолютные отметки (кровля – подошва), м",
    ), 42)
    for column, width in enumerate((24, 24, 19, 52, 48), 42):
        main.column_dimensions[get_column_letter(column)].width = width
        main.cell(1, column).alignment = Alignment(wrap_text=True, vertical="center")
    main.row_dimensions[1].height = max(main.row_dimensions[1].height or 0, 42)
    main["A1"].comment = Comment("Номер скважины со ссылкой открывает её записи на листе «Оруднение».", "Недра")
    main["AN1"].comment = Comment("Глубины от устья в метрах. AN — кровля, AO — подошва первого по глубине "
                                  "интервала ≥ 0,01 %. Все пересечения приведены в AS:AT и на листе «Оруднение».", "Недра")
    main["AP1"].comment = Comment("Первый по глубине интервал < 0,01 %. Все пересечения приведены в AS:AT.", "Недра")
    main["C1"].comment = Comment(
        "Абсолютная отметка уровня воды в метрах. Из отметки устья вычитается глубина до воды. "
        "На листе «Проверка» указаны источник глубины, координаты на чертеже и расхождения с подписью.",
        "Недра",
    )
    all_layers, all_ore, audit = [], [], []
    all_overlays, overlay_names = [], []
    interval_limits = []
    has_bottom_interval = False
    overlays_checked = False
    hatch_columns = ("Кандидат по легенде", "Сходство, 0–1", "Альтернатива по легенде", "Сходство альтернативы, 0–1")
    has_hatch_evidence = False
    has_model_votes = False
    detail_links = []
    bottom_notes = []
    layer_outcomes, ore_outcomes = [], []
    sheet_selection = project.get("legend_selection")
    empty_selections = []
    row = 2
    for profile in project["profiles"]:
        scale = profile.get("vertical_m_per_px")
        if scale is not None and numeric(scale, "Масштаб") <= 0:
            raise ValueError("Вертикальный масштаб должен быть положительным.")
        profile_name = str(profile["name"])
        selection = profile.get("legend_selection", sheet_selection)
        if catalog_selection(selection) and not profile["wells"]:
            empty_selections.append((profile_name, selection))
        for well in profile["wells"]:
            level = resolve_water_level(well, scale)
            number, elevation, water, depth, water_depth, used_scale, layers = measure_well(well, scale, water_level=level)
            contacts = sorted(well.get("contacts", []), key=lambda contact: contact["y"])
            tail = well.get("bottom_interval")
            if tail:
                upper = layers[-1][3] if layers else well["mouth_px"][1]
                bx, by = well["bottom_px"]
                if tail["top_y_px"] != upper or tail["bottom_y_px"] != by or by <= upper:
                    raise ValueError(f"Скважина {number}: нижний интервал расходится с границами ствола.")
                layers.append((absolute_elevation_at(well, by, scale), tail.get("lithology"), bx, by))
                contacts.append(tail)
                has_bottom_interval = True
            overlays_checked |= "overlays" in well
            entries, names = measure_overlays(well, layers, used_scale)
            overlay_names.extend(names)
            if entries:
                first = len(all_overlays)+2
                all_overlays.extend((row, profile_name, number, *entry) for entry in entries)
                detail_links.append((row, 2, OVERLAY_SHEET, first, len(all_overlays)+1))
            intervals = sorted(iter_ore_intervals(well, scale), key=lambda o: (o.top_depth_m, o.bottom_depth_m))
            template_number = int(number) if number.isascii() and number.isdigit() and not number.startswith("0") and len(number) <= 15 else number
            set_cells(main, row, (template_number, elevation, water))
            main.cell(row,3).number_format = "0.00"
            previous_y = well["mouth_px"][1]
            for layer, (value, lithology, x, y) in enumerate(layers, 1):
                contact = contacts[layer-1]
                terminal = contact is tail
                floor = None if terminal else value
                interval_limits.append(("Забой · подошва не вскрыта" if terminal else "Подошва",
                                        absolute_elevation_at(well, previous_y, scale), value))
                previous_y = y
                if layer <= 18:
                    set_cells(main, row, (floor, lithology), 2 * layer + 2)
                    if terminal:
                        main.cell(row, 2*layer+2).comment = Comment("Интервал прослежен до забоя. Отметка приведена на листе «Слои».", "Недра")
                layer_values = (row, profile_name, number, layer, floor, lithology, round(x, 2), y,
                                contact.get("source", well.get("interpretation")))
                if contact.get("hatch_match", {}).get("sampling") == "bottom_interval":
                    flanks = contact["hatch_match"]["flanks"]
                    votes = [vote for f in flanks for vote in (f, f.get("near_axis", {})) if vote.get("candidate")]
                    votes.sort(key=lambda vote: (vote["candidate"] == lithology, vote.get("score", 0)), reverse=True)
                    if votes:
                        has_hatch_evidence = True
                        has_model_votes |= contact["hatch_match"]["method"] == "synthetic"
                        first = votes[0]
                        other = next((f for f in votes if f["candidate"] != first["candidate"]), {})
                        layer_values += (first["candidate"], first.get("score"), other.get("candidate"), other.get("score"))
                    reason = contact["hatch_match"].get("review_reason")
                    if reason:
                        layer_values = (*layer_values[:8], " · ".join(filter(None,(layer_values[8],reason))), *layer_values[9:])
                elif contact.get("hatch_match"):
                    has_hatch_evidence = True
                    match = contact["hatch_match"]
                    has_model_votes |= match["method"] == "synthetic"
                    layer_values += (match["candidate"], match["score"], match["alternative"], match["alternative_score"])
                all_layers.append(layer_values)
            write_well_ore(main, row, intervals, len(all_ore)+2)
            for ore in intervals:
                details = ("label_text", "thickness_m", "grade_percent", "metal_thickness", "contour_category",
                           "contour_top_m", "contour_bottom_m")
                issue = ore.review_issue or ("Категория требует сверки" if ore.category is None else None)
                missing_z = None
                if ore.top_elevation_m is None:
                    missing_z = "Нет отметки устья" if elevation is None else "Нет высотной привязки наклонного ствола"
                all_ore.append((row, profile_name, number, ore.category, ore.top_depth_m, ore.bottom_depth_m,
                                ore.source, *(ore.entry.get(k) for k in details), issue, ore.top_elevation_m,
                                ore.bottom_elevation_m, ore.top_y_px, ore.bottom_y_px, missing_z,
                                ore.entry.get("grade_note")))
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
            label = (well.get("groundwater") or {}).get("label") or {}
            audit.append((
                row, profile_name, number, depth, water_depth, used_scale, len(layers),
                "уточнить" if any(o.category is None for o in intervals) else None,
                "см. лист «Оруднение»" if sum(o.category == ">=0.01" for o in intervals) > 1 else None,
                *well["mouth_px"], *well["bottom_px"],
                absolute_elevation_at(well, well["bottom_px"][1], scale),
                well.get("interpretation"), ", ".join(missing) or None,
                *[well.get("ocr_text", {}).get(key) for key in ("number","elevation_m","depth_m","water_depth_m")],
                "проверены" if well.get("labels_reviewed") else None,
                scale_source, scale_references,
                water, level.source, level.status, *(level.point_px or (None,None)),
                absolute_elevation_at(well, level.point_px[1], scale) if level.point_px else None,
                well.get("water_depth_m"), label.get("depth_m"), label.get("raw_text"), label.get("label_y"),
            ))
            if len(layers) > 18:
                first_extra = 2 + len(all_layers) - len(layers) + 18
                detail_links.append((row, 0, "Слои", first_extra, 1 + len(all_layers)))
            if intervals:
                detail_links.append((row, 1, "Оруднение", 2 + len(all_ore) - len(intervals), 1 + len(all_ore)))
            if catalog_selection(selection):
                identity = (row, profile_name, number)
                collect_search_results(layer_outcomes, 2 + len(all_layers) - len(layers), identity, selection,
                                       well.get("layer_search"), contacts, layers=True)
                ore_note = collect_search_results(ore_outcomes, 2 + len(all_ore) - len(intervals), identity, selection,
                                                  well.get("ore_search"), [ore.entry for ore in intervals],
                                                  layers=False, candidates=well.get("ore_candidates_px", ()))
                if not intervals:
                    set_cells(main, row, (ore_note,), 45)
                    main.cell(row, 45).alignment = Alignment(wrap_text=True, vertical="top")
            row += 1
    if row == 2 and not project["profiles"] and catalog_selection(sheet_selection):
        empty_selections.append((None, sheet_selection))
    if row == 2 and not empty_selections:
        raise ValueError("Добавьте хотя бы одну скважину перед выгрузкой.")
    if row == 2 and len(empty_selections) > 1:
        # A sheet-wide message is enough when there is no well to associate it with.
        empty_selections = [(None, sheet_selection or {})]
    for profile_name, selection in empty_selections:
        message = {"status": "no_wells", "reason": "Скважины не распознаны. Проверьте выбранную область разреза."}
        for outcomes, layers in ((layer_outcomes, True), (ore_outcomes, False)):
            collect_search_results(outcomes, 0, (None, profile_name, None), selection, message, [], layers=layers)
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
    if has_bottom_interval:
        all_layers = [values + (None,) * (len(layer_headers)-len(values)) + limits
                      for values, limits in zip(all_layers, interval_limits, strict=True)]
        layer_headers += ("Тип нижней границы", "Отметка кровли, м", "Отметка низа вскрытого интервала, м")
    write_rows(workbook, "Слои", layer_headers, all_layers)
    workbook["Слои"]["E1"].comment = Comment(
        "Абсолютная отметка подошвы = отметка устья − (Y подошвы − Y устья) × масштаб, м/px. "
        "Координаты устья, забоя и источник масштаба каждой скважины приведены на листе «Проверка».",
        "Недра",
    )
    if overlays_checked:
        layer_sheet = workbook["Слои"]
        for col in (layer_headers.index("Тектонические нарушения")+1, layer_headers.index("Геохимические типы осадков")+1):
            layer_sheet.column_dimensions[get_column_letter(col)].width = 38
    if has_bottom_interval:
        for col in range(len(layer_headers)-2, len(layer_headers)+1):
            workbook["Слои"].column_dimensions[get_column_letter(col)].width = 32
    write_rows(workbook, "Оруднение", (
        "Строка XLSX", "Профиль", "Скважина", "Категория", "Глубина кровли, м", "Глубина подошвы, м", "Источник",
        "Исходная подпись", "Мощность по подписи, м", "Содержание, %", "Метропроцент, м·%",
        "Категория по контуру", "Кровля контура, м", "Подошва контура, м", "Что проверить",
        "Абсолютная отметка кровли, м", "Абсолютная отметка подошвы, м",
        "Кровля Y, px", "Подошва Y, px", "Отсутствующая высотная привязка", "Пояснение к бортовой категории",
    ), all_ore)
    format_ore_sheet(workbook["Оруднение"])
    write_search_results(workbook["Слои"], layer_outcomes, "Слой", 9)
    write_search_results(workbook["Оруднение"], ore_outcomes, "Рудный интервал", 7)
    if not all_layers and not layer_outcomes:
        workbook["Слои"]["A1"].comment = Comment(
            "В проекте нет записанных слоёв. Проверьте интерпретацию профиля и выбор легенды.", "Недра")
    if not all_ore and not ore_outcomes:
        workbook["Оруднение"]["A1"].comment = Comment(
            "В проекте нет измеренных рудных интервалов. Для вывода о наличии руды сверьте контуры и подписи.", "Недра")
    write_rows(workbook, "Проверка", (
        "Строка XLSX", "Профиль", "Скважина", "Глубина, м", "Глубина до воды, м", "Масштаб, м/px",
        "Количество слоёв", "Неизвестная категория", "Несколько интервалов ≥ 0,01%",
        "Устье X, px", "Устье Y, px", "Забой X, px", "Забой Y, px", "Расчётная отметка забоя, м",
        "Источник интерпретации", "Пропущенные исходные данные",
        "Номер OCR", "Устье OCR", "Глубина забоя OCR", "Глубина до воды OCR", "Подписи после сверки",
        "Источник масштаба", "Опорные скважины",
        "Уровень подземных вод, м абс.", "Источник уровня воды", "Статус уровня воды",
        "Уровень воды X, px", "Уровень воды Y, px", "Отметка по рисунку, м абс.",
        "Исходная глубина до воды, м", "Глубина по подписи у указателя, м",
        "Подпись у указателя OCR", "Подпись у указателя Y, px",
    ), audit)
    review = workbook["Проверка"]
    for column, width in enumerate((22,36,55,17,17,23,23,23,23,23),24):
        review.column_dimensions[get_column_letter(column)].width = width
        review.cell(1,column).alignment = Alignment(wrap_text=True, vertical="center")
    for cells in review.iter_rows(min_row=2, min_col=24, max_col=30):
        cells[0].number_format = cells[5].number_format = "0.00"
        cells[2].alignment = Alignment(wrap_text=True, vertical="top")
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

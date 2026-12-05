"""Convert raster annotations to elevations and export the case workbook."""

import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from openpyxl import load_workbook

from section_calibration import own_vertical_scale, vertical_scale
from openpyxl.worksheet.hyperlink import Hyperlink


ORE_CATEGORIES = ("<0.01", ">=0.01")
TEMPLATE = Path(__file__).with_name("Разрез_1.xlsx")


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
        value = round(elevation - (y - mouth_y) * scale, 4) if elevation is not None and scale is not None else None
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


def export_workbook(project, output, template=TEMPLATE):
    if Path(output).suffix.lower() != ".xlsx":
        raise ValueError("Укажите выходной файл с расширением .xlsx.")
    if Path(output).resolve() == Path(template).resolve():
        raise ValueError("Выходной файл должен отличаться от шаблона.")
    workbook = load_workbook(template)
    main = workbook.active
    main.delete_rows(2, main.max_row - 1)
    all_layers, all_ore, audit = [], [], []
    detail_links = []
    row = 2
    for profile in project["profiles"]:
        scale = profile.get("vertical_m_per_px")
        if scale is not None and numeric(scale, "Масштаб") <= 0:
            raise ValueError("Вертикальный масштаб должен быть положительным.")
        profile_name = str(profile["name"])
        for well in profile["wells"]:
            number, elevation, water, depth, water_depth, used_scale, layers = measure_well(well, scale)
            intervals = list(ore_rows(well))
            matching = [(upper, lower) for category, upper, lower, _ in intervals if category == ">=0.01"]
            template_number = int(number) if number.isascii() and number.isdigit() and not number.startswith("0") and len(number) <= 15 else number
            set_cells(main, row, (template_number, elevation, water))
            contacts = sorted(well.get("contacts", []), key=lambda contact: contact["y"])
            for layer, (value, lithology, x, y) in enumerate(layers, 1):
                if layer <= 18:
                    set_cells(main, row, (value, lithology), 2 * layer + 2)
                all_layers.append((row, profile_name, number, layer, value, lithology, round(x, 2), y,
                                   contacts[layer-1].get("source", well.get("interpretation"))))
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
            if scale is not None:
                scale_source = "Заданный масштаб профиля"
            elif own_vertical_scale(well) is not None:
                scale_source = "Глубина и высота ствола"
            elif used_scale is not None:
                calibration = well["scale_calibration"]
                scale_source = calibration["source"]
                if "reference_z_m" in calibration:
                    scale_source += f' ({calibration["reference_z_m"]:g} м, OCR «{calibration["reference_label"]}»)'
                scale_references = ", ".join(map(str, calibration["reference_wells"]))
            audit.append((
                row, profile_name, number, depth, water_depth, used_scale, len(layers),
                "уточнить" if any(category is None for category, *_ in intervals) else None,
                "см. лист «Оруднение»" if len(matching) > 1 else None,
                *well["mouth_px"], *well["bottom_px"],
                round(elevation - (well["bottom_px"][1] - well["mouth_px"][1]) * used_scale, 4)
                if elevation is not None and used_scale is not None else None,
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
    write_rows(workbook, "Слои", (
        "Строка XLSX", "Профиль", "Скважина", "Слой", "Подошва, м", "Литология", "X, px", "Y, px", "Источник",
    ), all_layers)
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
    first_link_column = review.max_column + 1
    set_cells(review, 1, ("Слои после 18-го", "Все интервалы оруднения"), first_link_column)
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

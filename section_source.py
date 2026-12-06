"""Открытие растра или страницы локального архива и сохранение привязки к проекту."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from axcore.pdf import open_archive


PDF_MAX_DIM = 4500


def read_sheet(path, page=None, max_dim=PDF_MAX_DIM, archive=None):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        if not isinstance(page, int) or page < 1:
            raise ValueError("Укажите номер страницы PDF, начиная с 1.")
        if not isinstance(max_dim, int) or max_dim <= 0:
            raise ValueError("Размер страницы должен быть положительным числом пикселей.")
        if archive is None:
            archive = open_archive(path)
        if page > len(archive):
            raise ValueError(f"В PDF доступно страниц: {len(archive)}.")
        try:
            rgb = archive.page_image(page - 1, max_dim)
        except (KeyError, AttributeError) as error:
            raise ValueError("На странице нет встроенного растрового листа. Откройте её как JPG или PNG.") from error
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    if page is not None:
        raise ValueError("Номер страницы применяется только к PDF.")
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать растр {path.name}.")
    return image


def source_path(project_file, project):
    path = Path(project["image"])
    adjacent = Path(project_file).resolve().parent / path
    return adjacent if adjacent.is_file() else path.resolve()


def save_project(project, output):
    from section_groundwater_profile import record_water_elevations
    output = Path(output).resolve()
    image = Path(project["image"]).resolve()
    if output.suffix.lower() != ".json" or output == image:
        raise ValueError("Выберите отдельный файл JSON для разметки.")
    try:
        source = os.path.relpath(image, output.parent)
    except ValueError:  # Буквы дисков различаются.
        source = str(image)
    record_water_elevations(project)
    text = json.dumps(project | {"image": source}, ensure_ascii=False, indent=2, allow_nan=False)
    with NamedTemporaryFile(mode="w", dir=output.parent, suffix=".tmp", encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(text + "\n", encoding="utf-8")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)

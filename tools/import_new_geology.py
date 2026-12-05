"""Reproduce the six lithology atlases from their original raster PDFs."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from axcore.pdf import open_archive


def build_layouts(pdf_dir, output):
    from section_legend_model import SOURCES, legend_layout
    sources = json.loads((ROOT / "validation/new_geology_sources.json").read_text(encoding="utf-8"))
    references = {}
    for key,source in SOURCES.items():
        info = sources[source]
        path = next(pdf_dir/name for name in info["filenames"] if (pdf_dir/name).is_file())
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"Исходный архив изменился: {path.name}")
        references[key] = legend_layout(open_archive(path).page_image(info["legend_page"]-1,1000))
    part1 = pdf_dir/"полная 1 папка .pdf"
    if part1.is_file():
        with part1.open("rb") as stream:
            expected = "48d31465e85f16b054a333c34145642100e926de5f00e4badd052c90d9e0585f"
            if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:
                raise ValueError("Исходный архив приложения 10 изменился.")
        references["appendix10"] = legend_layout(open_archive(part1).page_image(8,1000))
    np.savez_compressed(output,**references)


def build(pdf_dir, output, field_output=None):
    sources = json.loads((ROOT / "validation/new_geology_sources.json").read_text(encoding="utf-8"))
    with (ROOT / "validation/new_geology_swatch_boxes.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    colors, gray, names, ids, pages = [], [], [], [], []
    field_colors, field_names, field_ids, field_pages = [], [], [], []
    field_rows = []
    if field_output is not None:
        with (ROOT / "validation/new_geology_field_boxes.csv").open(encoding="utf-8", newline="") as stream:
            field_rows = list(csv.DictReader(stream))
    for source_id, info in sources.items():
        file = next((pdf_dir/name for name in info["filenames"] if (pdf_dir/name).is_file()), None)
        if file is None:
            raise FileNotFoundError(info["filenames"][0])
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"{file.name}: содержимое PDF отличается от проверенного оригинала")
        archive = open_archive(file)
        page = info["legend_page"]
        image = archive.page_image(page-1, None)
        if len(archive) != info["pages"] or list(image.size) != info["raster_size"]:
            raise ValueError(f"{file.name}: размеры листа или число страниц отличаются")
        for row in (r for r in rows if r["source"] == source_id):
            x1,y1,x2,y2 = (int(row[k]) for k in ("left","top","right","bottom"))
            if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
                raise ValueError(f"{file.name}: образец вне листа {row}")
            crop = image.crop((x1,y1,x2,y2)).convert("RGB")
            # Подтипы в составной ячейке занимают лишь часть условного знака.
            # Масштаб одинаков внутри одного каталога. Малый фрагмент повторяется,
            # чтобы цифры, разделители ячеек и соседняя порода не попадали в образец.
            w = max(1, round(96 * crop.width / int(row["full_width"])))
            h = max(1, round(48 * crop.height / int(row["full_height"])))
            tile = np.asarray(crop.resize((w,h), Image.Resampling.LANCZOS))
            rgb = np.tile(tile, ((48+h-1)//h, (96+w-1)//w, 1))[:48,:96]
            colors.append(rgb[:,:,::-1])
            gray.append(np.asarray(Image.fromarray(rgb).convert("L")))
            names.append(row["lithology"])
            ids.append(source_id)
            pages.append(page)
        regions = [r for r in field_rows if r["source"] == source_id]
        for field_page in sorted({int(r["page"]) for r in regions}):
            if field_page == page:
                raise ValueError(f"{file.name}: контрольный фрагмент попал на страницу легенды")
            drawing = archive.page_image(field_page-1, 5000)
            w,h = archive.page_size(field_page-1)
            for row in (r for r in regions if int(r["page"]) == field_page):
                x1,y1,x2,y2 = (int(row[k]) for k in ("left","top","right","bottom"))
                if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h) or row["lithology"] not in names:
                    raise ValueError(f"Недопустимый контрольный фрагмент: {row}")
                box = (round(x1*drawing.width/w),round(y1*drawing.height/h),
                       round(x2*drawing.width/w),round(y2*drawing.height/h))
                rgb = drawing.crop(box).convert("RGB").resize((96,48), Image.Resampling.LANCZOS)
                field_colors.append(np.asarray(rgb)[:,:,::-1])
                field_names.append(row["lithology"])
                field_ids.append(source_id)
                field_pages.append(field_page)
    if len(names) != len(rows):
        raise ValueError("Для части размеченных образцов отсутствует исходный PDF")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, patches=np.stack(gray), bgr=np.stack(colors),
                        names=np.asarray(names), sources=np.asarray(ids), pages=np.asarray(pages))
    print(f"{len(names)} образцов, {len(set(names))} подписей, {len(sources)} листов легенд")
    if field_output is not None:
        if len(field_colors) != len(field_rows):
            raise ValueError("Не все контрольные фрагменты найдены")
        field_output.parent.mkdir(parents=True, exist_ok=True)
        field_gray = [np.asarray(Image.fromarray(bgr[:,:,::-1]).convert("L")) for bgr in field_colors]
        np.savez_compressed(field_output, patches=np.stack(field_gray), bgr=np.stack(field_colors),
                            names=np.asarray(field_names), sources=np.asarray(field_ids), pages=np.asarray(field_pages))
        print(f"Контроль физических разрезов: {len(field_names)} фрагментов, {len(set(field_names))} подписей")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "legend/new_geology.npz")
    parser.add_argument("--field-output", type=Path, help="Сохранить отдельно сверенные фрагменты реальных разрезов")
    parser.add_argument("--layout-output", type=Path, help="Подготовить только миниатюры для опознания страниц легенд")
    args = parser.parse_args()
    if args.layout_output:
        build_layouts(args.pdf_dir,args.layout_output)
    else:
        build(args.pdf_dir, args.output, args.field_output)

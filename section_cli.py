"""Run recognition on raster profiles and export reviewed annotations."""

import argparse
import json
from pathlib import Path


def detect(args):
    import cv2
    from rapidocr_onnxruntime import RapidOCR

    from section_cv import detect_profile, write_overlay
    from section_calibration import apply_profile_calibration
    from section_layout import profile_regions
    from section_geology import current_legend
    from section_legend_model import SOURCES, identify_archive
    from section_source import PDF_MAX_DIM, open_archive, read_sheet, save_project

    destinations = [args.output.resolve()]
    if args.legend not in ("auto","none","appendix10","sample_xlsx",*SOURCES):
        raise ValueError(f"Неизвестный каталог пород {args.legend}.")
    if args.overlay:
        destinations.append(args.overlay.resolve())
    if args.xlsx:
        from section_export import EXPORT_TEMPLATE, TEMPLATE
        destinations.append(args.xlsx.resolve())
        if args.xlsx.resolve() in (TEMPLATE.resolve(),EXPORT_TEMPLATE.resolve()) or args.xlsx.suffix.lower() != ".xlsx":
            raise ValueError("Укажите отдельный выходной файл .xlsx.")
    if args.image.resolve() in destinations or len(set(destinations)) != len(destinations):
        raise ValueError("Пути исходного растра, разметки и наложения должны различаться.")
    if args.output.suffix.lower() != ".json":
        raise ValueError("Для разметки укажите выходной файл с расширением .json.")
    if args.overlay and args.overlay.suffix.lower() != ".png":
        raise ValueError("Для наложения укажите выходной файл с расширением .png.")
    cv2.setNumThreads(2)
    page = args.page if args.page is not None else (1 if args.image.suffix.lower() == ".pdf" else None)
    max_dim = PDF_MAX_DIM if args.max_dim is None else args.max_dim
    archive = open_archive(args.image) if args.legend == "auto" and args.image.suffix.lower() == ".pdf" else None
    image = read_sheet(args.image, page, max_dim, archive)
    legend = identify_archive(args.image, archive) if args.legend == "auto" else current_legend(args.legend)
    ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    profiles = []
    for index, bounds in enumerate(args.profile or profile_regions(image), 1):
        wells = detect_profile(image, ocr, bounds)
        apply_profile_calibration(wells, image, ocr, bounds, read_horizons=legend in SOURCES)
        if legend and legend!="none":
            from section_geology import interpret_profile
            interpret_profile(image,wells,ocr,bounds,legend,rock_method=args.rock_method)
        profiles.append({"name": f"Профиль {index}", "bounds_px": bounds, "vertical_m_per_px": None, "wells": wells})
        print(f"Профиль {index}: найдено скважин {len(wells)}.", flush=True)
    project = {"image": str(args.image), "image_size_px": list(reversed(image.shape[:2])), "profiles": profiles}
    if legend and legend!="none":
        project["legend"] = legend
        project["rock_method"] = args.rock_method
    if page is not None:
        project.update(pdf_page=page, pdf_max_dim=max_dim)
    save_project(project, args.output)
    if args.overlay:
        write_overlay(args.overlay, image, profiles)
    if args.xlsx:
        from section_export import export_workbook
        export_workbook(project,args.xlsx)


def export(args):
    from section_export import export_workbook
    from section_geology import LEGENDS, upgrade_overlays, uses_retired_catalog
    from section_source import PDF_MAX_DIM, read_sheet, source_path

    project = json.loads(args.project.read_text(encoding="utf-8-sig"))
    key = project.get("legend")
    if key in LEGENDS and not uses_retired_catalog(project) and any(
        w.get("overlay_legend") != key or "overlays" not in w for p in project["profiles"] for w in p["wells"]
    ):
        raster = source_path(args.project,project)
        if raster.is_file():
            image = read_sheet(raster,project.get("pdf_page"),project.get("pdf_max_dim",PDF_MAX_DIM))
            if list(image.shape[1::-1]) != project["image_size_px"]:
                raise ValueError("Размер исходного листа отличается от сохранённой разметки.")
            upgrade_overlays(project,image)
        else:
            print("Исходный растр недоступен. Выгружаются сохранённые интервалы.")
    count = export_workbook(project, args.output, project_file=args.project)
    print(f"{args.output}: выгружено скважин {count}.")


def main():
    parser = argparse.ArgumentParser(description="Распознавание и выгрузка данных геологических разрезов")
    commands = parser.add_subparsers(dest="command", required=True)
    detect_parser = commands.add_parser("detect", help="Найти скважины и распознать числовые подписи")
    detect_parser.add_argument("image", type=Path)
    detect_parser.add_argument("output", type=Path)
    detect_parser.add_argument("--page", type=int, help="Страница растрового PDF, начиная с 1. По умолчанию первая.")
    detect_parser.add_argument("--max-dim", type=int, help="Максимальная сторона страницы PDF в пикселях.")
    detect_parser.add_argument("--overlay", type=Path, help="Сохранить PNG со стволами и кандидатами контактов.")
    detect_parser.add_argument("--legend", default="auto", metavar="КАТАЛОГ",
                               help="auto, none или appendix с номером 9, 10, 13, 17, 22, 23, 30. Для Разрез_1.jpg выбирается appendix23.")
    detect_parser.add_argument("--xlsx", type=Path, help="Сразу выгрузить результат распознавания в Excel.")
    detect_parser.add_argument("--rock-method", choices=("auto","model","synthetic","symbols","overlap"), default="auto",
                               help="Автовыбор распознаёт штриховку по обозначениям соответствующей легенды.")
    detect_parser.add_argument("--profile", nargs=4, type=int, action="append", metavar=("X1", "Y1", "X2", "Y2"),
                               help="Область профиля в пикселях. Можно указать несколько раз.")
    detect_parser.set_defaults(run=detect)
    export_parser = commands.add_parser("export", help="Выгрузить проверенные данные в XLSX")
    export_parser.add_argument("project", type=Path)
    export_parser.add_argument("output", type=Path)
    export_parser.set_defaults(run=export)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, KeyError, TypeError, ValueError, ImportError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()

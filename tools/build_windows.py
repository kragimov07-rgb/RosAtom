"""Собирает автономную Windows-версию приложения из локально установленных библиотек."""

import argparse
import json
import os
import platform
import sys
import tempfile
import zipfile
from importlib.metadata import distributions
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from section_export import TEMPLATE, export_workbook
from section_source import PDF_MAX_DIM, read_sheet, source_path


def installed_files(site):
    packages = {canonicalize_name(dist.metadata["Name"]): dist for dist in distributions(path=[str(site)])}
    pending = [Requirement(line) for line in (ROOT/"requirements.txt").read_text().splitlines() if line.strip()]
    included = set()
    files = set()
    while pending:
        requirement = pending.pop()
        if requirement.marker and not requirement.marker.evaluate():
            continue
        name = canonicalize_name(requirement.name)
        if name in included:
            continue
        if name not in packages:
            raise ValueError(f"В каталоге зависимостей отсутствует {name}.")
        dist = packages[name]
        if not requirement.specifier.contains(dist.version, prereleases=True):
            raise ValueError(f"Установлен {name} {dist.version}, требуется {requirement.specifier}.")
        included.add(name)
        pending.extend(Requirement(dep) for dep in dist.requires or [])
        for item in dist.files or []:
            rel = Path(item)
            if rel.is_absolute() or ".." in rel.parts or "__pycache__" in rel.parts or rel.suffix == ".pyc":
                continue
            if (site/rel).is_file():
                files.add(rel)
    if not any(path.suffix == ".onnx" for path in files):
        raise ValueError("В установке OCR отсутствуют локальные модели ONNX.")
    return sorted(files)


def add_tree(archive, directory, target, exclude=()):
    for current, dirs, filenames in os.walk(directory):
        dirs[:] = [name for name in sorted(dirs) if name not in {"__pycache__", *exclude}]
        for name in sorted(filenames):
            file = Path(current, name)
            if file.suffix.lower() not in {".pyc", ".pdb"}:
                archive.write(file, target/file.relative_to(directory))


def add_demo(archive, project_file, staging):
    project = json.loads(project_file.read_text(encoding="utf-8-sig"))
    source = source_path(project_file, project)
    if source.suffix.lower() == ".pdf":
        import cv2
        image = read_sheet(source, project.pop("pdf_page"), project.pop("pdf_max_dim", PDF_MAX_DIM))
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Не удалось подготовить лист для демонстрации.")
        name = "sheet.png"
        archive.writestr("demo/"+name, png.tobytes())
    else:
        name = "sheet" + source.suffix.lower()
        archive.write(source, "demo/"+name)
    project["image"] = name
    archive.writestr("demo/review.json", json.dumps(project, ensure_ascii=False, indent=2))
    result = staging/"result.xlsx"
    export_workbook(project, result)
    archive.write(result, "demo/result.xlsx")


def build(output, site, demo):
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64","x86_64") or sys.maxsize<=2**32:
        raise ValueError("Соберите пакет в Windows x64 с локальным 64-разрядным Python и Tk.")
    runtime = Path(sys.base_prefix)
    py = f"python{sys.version_info.major}{sys.version_info.minor}"
    if not (runtime/"tcl").is_dir():
        raise ValueError("В исходной установке Python отсутствует Tcl/Tk.")
    site = site.resolve()
    files = installed_files(site)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        with zipfile.ZipFile(staging/"bundle.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            for name in ("python.exe", "pythonw.exe", "python3.dll", py+".dll", "LICENSE.txt"):
                archive.write(runtime/name, "runtime/"+name)
            system_dlls = Path(os.environ["SystemRoot"])/"System32"
            for name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll"):
                dll = system_dlls/name if (system_dlls/name).is_file() else runtime/name
                archive.write(dll, "runtime/"+name)
            for name in ("DLLs", "tcl", "Lib"):
                add_tree(archive, runtime/name, Path("runtime")/name, ("site-packages", "test", "tests", "ensurepip"))
            # Изолированный Python не ищет пакеты в системной установке или в PYTHONPATH.
            archive.writestr("runtime/"+py+"._pth", ".\nDLLs\nLib\nLib/site-packages\n..\n")
            for rel in files:
                archive.write(site/rel, Path("runtime/Lib/site-packages")/rel)
            for file in sorted(ROOT.glob("section_*.py")):
                archive.write(file, file.name)
            for name in ("axcore", "legend"):
                add_tree(archive, ROOT/name, Path(name))
            for file in (TEMPLATE, ROOT/"start_app.cmd", ROOT/"README.md"):
                archive.write(file, file.name)
            if demo:
                add_demo(archive, demo, staging)
        (staging/"bundle.zip").replace(output)
    print(f"{output} · {output.stat().st_size/1024**2:.1f} МиБ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--packages", type=Path, default=Path(sys.prefix)/"Lib/site-packages")
    parser.add_argument("--demo", type=Path, help="Сохранённая разметка для демонстрации")
    args = parser.parse_args()
    build(args.output, args.packages, args.demo)

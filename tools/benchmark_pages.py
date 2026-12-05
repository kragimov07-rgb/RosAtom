"""Сравнить две копии приложения на одинаковых растрах через штатный detect."""

import argparse
import hashlib
import json
import runpy
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def detect_from(code):
    # В RapidOCR 1.2.3 аргументы конструктора не ограничивают потоки ONNX.
    # В измерениях обеих версий фиксируем число потоков, сохраняя модели и ответы.
    from onnxruntime import SessionOptions
    from rapidocr_onnxruntime import utils
    from unittest.mock import patch

    def options():
        settings = SessionOptions()
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        for pool in ("intra_op", "inter_op"):
            settings.add_session_config_entry("session." + pool + ".allow_spinning", "0")
        return settings

    sys.path.insert(0, str(code))
    with patch.object(utils, "SessionOptions", options):
        runpy.run_path(str(code / "section_cli.py"), run_name="__main__")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def benchmark(output, code, selected):
    from run_validation import validation_cases
    from check_new_wells import AREA

    cases = validation_cases() + [
        ("17905_p11", ROOT / "17905.pdf", ["--page","11","--max-dim","3909","--legend","appendix30"], [AREA]),
        ("18118_p12", ROOT / "18118.pdf", ["--page","12","--max-dim","4200"], [(25,1310,2990,1990)]),
    ]
    unknown = set(selected) - {name for name, *_ in cases}
    if unknown:
        raise ValueError(f"Неизвестные листы: {sorted(unknown)}")
    if selected:
        cases = sorted((case for case in cases if case[0] in selected), key=lambda case:selected.index(case[0]))
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted([*code.glob("section_*.py"), *(code / "axcore").glob("*.py"), *(code / "legend").glob("*")])
    files = {path.relative_to(code).as_posix(): sha(path) for path in paths if path.is_file()}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    (output / "implementation.json").write_text(json.dumps({"sha256":digest,"files":files}, indent=2), encoding="utf-8")
    inputs = {}
    for name, raster, options, areas in cases:
        if raster not in inputs:
            inputs[raster] = sha(raster)
        project = output / (name + ".json")
        command = [sys.executable, str(Path(__file__).resolve()), "--cli-from", str(code), "detect",
                   str(raster), str(project), *options, "--xlsx", str(project.with_suffix(".xlsx")),
                   "--overlay", str(output / (name + "_overlay.png"))]
        for area in areas:
            command.extend(["--profile", *map(str, area)])
        start = time.monotonic()
        subprocess.run(command, check=True)
        seconds = round(time.monotonic() - start, 3)
        data = json.loads(project.read_text(encoding="utf-8"))
        row = {"file":raster.name,"source_sha256":inputs[raster],"page":data.get("pdf_page"),
               "image_size_px":data["image_size_px"],"bounds_px":areas,"legend":data.get("legend"),
               "manual_edits":0,"calibration":"automatic","implementation_sha256":digest,
               "wall_seconds":seconds,"onnx_threads":{"intra":2,"inter":1}}
        (output / (name + "_run.json")).write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{name}: {seconds:.1f} с", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cli-from"]:
        code = Path(sys.argv[2]).resolve()
        del sys.argv[1:3]
        detect_from(code)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("output", type=Path)
        parser.add_argument("--code", type=Path, default=ROOT, help="Каталог исходников сравниваемой версии")
        parser.add_argument("--only", nargs="+", default=[])
        params = parser.parse_args()
        benchmark(params.output.resolve(), params.code.resolve(), params.only)

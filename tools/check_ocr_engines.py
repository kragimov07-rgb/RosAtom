"""Compare OCR engines on the same recorded single-line crops from geological sections."""

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw
from rapidocr_onnxruntime import RapidOCR, utils
from onnxruntime import SessionOptions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from section_score import edits
from section_source import read_sheet

FIXTURES = ROOT / "work" / "ocr_engines" / "regions.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def session_options():
    options = SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    for pool in ("intra_op", "inter_op"):
        options.add_session_config_entry("session." + pool + ".allow_spinning", "0")
    return options


def ocr_input(crop, field):
    if field == "water_depth_m":
        blue, green, red = np.moveaxis(crop.astype(np.int16), 2, 0)
        gray = np.where((blue-red > 24) & (green-red > 12), 0, 255).astype(np.uint8)
    else:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if field == "number":
        # A horizontal underline is outside the identifier. Keep decimal points and letters.
        bars = np.flatnonzero(np.mean(gray < 165, axis=1) > .72)
        bars = bars[bars >= gray.shape[0]*.63]
        if bars.size:
            gray = gray[:bars[0]]
    width = max(1, round(40*gray.shape[1]/gray.shape[0]))
    enlarged = cv2.resize(gray, (width, 40), interpolation=cv2.INTER_CUBIC)
    framed = cv2.copyMakeBorder(enlarged, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
    ok, encoded = cv2.imencode(".png", framed)
    if not ok:
        raise ValueError("Could not encode the OCR input")
    return encoded.tobytes(), framed


def tesseract_info(requested):
    executable = requested or shutil.which("tesseract")
    if not executable:
        for env, subdir in (("ProgramFiles", "Tesseract-OCR"), ("LOCALAPPDATA", "Programs/Tesseract-OCR")):
            if os.environ.get(env):
                path = Path(os.environ[env]) / subdir / "tesseract.exe"
                if path.is_file():
                    executable = str(path)
                    break
    if not executable:
        raise FileNotFoundError("Tesseract not found. Use --tesseract for the executable or --tessdata for the Python binding.")
    def output(*args):
        return subprocess.check_output([executable,*args], stderr=subprocess.STDOUT, timeout=30).decode("utf-8","replace")
    languages = output("--list-langs").splitlines()[1:]
    available = {line.strip() for line in languages if line.strip()}
    if not ({"eng", "rus"} & available):
        raise ValueError("Tesseract requires local eng or rus traineddata for this benchmark")
    return {"backend":"cli","executable":str(executable), "version":output("--version").splitlines()[0],
            "available_languages":sorted(available), "number_languages":"+".join(x for x in ("rus","eng") if x in available),
            "measurement_language":"eng" if "eng" in available else "rus"}


def tesseract_line(engine, png, lang):
    run = subprocess.run([engine["executable"], "stdin", "stdout", "-l", lang, "--psm", "7"],
                         input=png, capture_output=True, timeout=30, check=True)
    return run.stdout.decode("utf-8").strip()


def tesserocr_reader(data_dir, stack):
    import tesserocr

    # libtesseract Windows builds may fail on absolute paths with non-ASCII components.
    # The local models are below the working directory, so its prefix can be omitted.
    if data_dir.resolve().is_relative_to(Path.cwd()):
        data_dir = data_dir.resolve().relative_to(Path.cwd())
    _, languages = tesserocr.get_languages(str(data_dir))
    available = set(languages)
    if not ({"eng","rus"} & available):
        raise ValueError(f"No eng or rus traineddata in {data_dir}")
    numbers = "+".join(x for x in ("rus","eng") if x in available)
    numeric = "eng" if "eng" in available else "rus"
    start = time.perf_counter()
    engines = {lang:stack.enter_context(tesserocr.PyTessBaseAPI(path=str(data_dir),lang=lang,
                     psm=tesserocr.PSM.SINGLE_LINE)) for lang in sorted({numeric,numbers} | (available & {"rus","eng"}))}
    startup_ms = round((time.perf_counter()-start)*1000,3)
    models = {}
    for lang in ("eng","rus"):
        if lang in available:
            with (data_dir/(lang+".traineddata")).open("rb") as stream:
                models[lang] = hashlib.file_digest(stream, "sha256").hexdigest()
    info = {"backend":"tesserocr","version":tesserocr.tesseract_version().splitlines()[0],
            "binding_version":version("tesserocr"),"available_languages":sorted(available),"model_sha256":models,
            "startup_ms_all_languages":startup_ms,"number_languages":numbers,"measurement_language":numeric}

    def recognize(png, lang):
        api = engines[lang]
        api.ClearAdaptiveClassifier()
        with Image.open(io.BytesIO(png)) as image:
            api.SetImage(image)
            return api.GetUTF8Text().strip()
    return info, recognize


def timed(function, *args):
    start = time.perf_counter()
    raw = function(*args)
    return {"raw":raw,"normalized":raw.strip().replace(",","."),"ms":round((time.perf_counter()-start)*1000, 3)}


def rapid_line(engine, png, single_line=True):
    det, cls = engine.use_text_det, engine.use_angle_cls
    try:
        if single_line:
            engine.use_text_det = engine.use_angle_cls = False
        lines, _ = engine(png)
        return "".join(text for _,text,_ in lines or [])
    finally:
        engine.use_text_det, engine.use_angle_cls = det, cls


def measure(engine_path, output, data_dir, stack):
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    start = time.perf_counter()
    with patch.object(utils, "SessionOptions", session_options):
        rapid = RapidOCR()
    rapid_start_ms = round((time.perf_counter()-start)*1000, 3)
    if data_dir:
        tess, recognize = tesserocr_reader(data_dir, stack)
    else:
        tess = tesseract_info(engine_path)
        def recognize(png, lang):
            return tesseract_line(tess, png, lang)
    observations, samples, sources = [], [], {}
    for case, spec in read(FIXTURES)["sheets"].items():
        run = read(ROOT/"work"/"validation_after"/(case+"_run.json"))
        proj = read(ROOT/"work"/"validation_after"/(case+".json"))
        source = ROOT / run["file"]
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != run["source_sha256"]:
            raise ValueError(f"{case}: source SHA-256 differs")
        page = read_sheet(source, run["page"], proj["pdf_max_dim"])
        h, w = page.shape[:2]
        if [w,h] != run["image_size_px"]:
            raise ValueError(f"{case}: raster dimensions differ")
        sources[case] = {"file":source.name,"pdf_page":run["page"],"image_size_px":[w,h],"sha256":digest,
                         "pdf_max_dim":proj["pdf_max_dim"],"profile_bounds_px":run["bounds_px"]}
        for order, field, box in spec["locations"]:
            x1,y1,x2,y2 = box
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError(f"{case}: crop outside the rendered page")
            png, ready = ocr_input(page[y1:y2,x1:x2], field)
            samples.append((f"{case} #{order} {field}", ready))
            lang = tess["number_languages"] if field=="number" else tess["measurement_language"]
            row = {"sheet":case,"split":spec["split"],"well_order":order,"field":field,"box_px":box,
                   "input_png_sha256":hashlib.sha256(png).hexdigest(),
                   "rapidocr":timed(rapid_line, rapid, png),
                   "rapidocr_default":timed(rapid_line, rapid, png, False),
                   "tesseract":timed(recognize, png, lang)}
            row["tesseract"]["language"] = lang
            if field=="number" and lang == "rus+eng":
                for single_lang in ("eng","rus"):
                    row[f"tesseract_{single_lang}_identifier"] = timed(recognize, png, single_lang)
            observations.append(row)
    columns = 3
    cell_w = max(280, max(pixels.shape[1] for _,pixels in samples)+16)
    montage = Image.new("RGB",(columns*cell_w, ((len(samples)+columns-1)//columns)*82),"#e5e9ec")
    for i,(label,pixels) in enumerate(samples):
        x, y = (i%columns)*cell_w, (i//columns)*82
        ImageDraw.Draw(montage).text((x+5,y+2),label,fill="black")
        montage.paste(Image.fromarray(pixels),(x+5,y+20))
    montage.save(output/"ocr_inputs.png")

    # Ground truth is loaded only after BOTH engines have finished.
    references = {}
    with (ROOT/"validation"/"numeric_labels.csv").open(encoding="utf-8",newline="") as stream:
        for reference in csv.DictReader(stream):
            references.setdefault((reference["sheet"],reference["profile"]), []).append(reference)
    for row in observations:
        ref = references[row["sheet"],"1"][row["well_order"]-1]
        row["reference"] = ref[row["field"]]
        for name in ("rapidocr", "rapidocr_default", "tesseract", "tesseract_eng_identifier","tesseract_rus_identifier"):
            result = row.get(name)
            if result is not None:
                result["edit_distance"] = edits(row["reference"],result["normalized"])
    groups = {}
    for group in ("recovered","remaining_error","held_out_profile","all"):
        rows = [r for r in observations if group=="all" or r["split"]==group]
        symbols = sum(len(r["reference"]) for r in rows)
        summary = {"fields":len(rows),"symbols":symbols}
        for name in ("rapidocr","rapidocr_default","tesseract"):
            values = [r[name] for r in rows if r[name] is not None]
            summary[name] = None
            if values:
                errors = sum(v["edit_distance"] for v in values)
                summary[name] = {"exact":sum(v["edit_distance"]==0 for v in values),"edits":errors,
                                 "symbol_accuracy":max(0,1-errors/symbols),
                                 "median_ms":round(statistics.median(v["ms"] for v in values),3)}
        groups[group] = summary
    report = {"scope":"Recognition on prelocated lines, including a previously held-out profile. No automatic localization score.",
              "rapidocr_version":version("rapidocr-onnxruntime"),"rapidocr_startup_ms":rapid_start_ms,
              "tesseract_info":tess,"sources":sources,"groups":groups,"observations":observations}
    (output/"comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(groups, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--tesseract", help="Path to the local tesseract executable")
    backend.add_argument("--tessdata",type=Path, help="Use the local tesserocr binding and this traineddata directory")
    parser.add_argument("--output", type=Path, default=ROOT / "work" / "ocr_engines_repeat")
    args = parser.parse_args()
    with ExitStack() as stack:
        measure(args.tesseract, args.output, args.tessdata, stack)

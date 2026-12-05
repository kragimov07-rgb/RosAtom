"""Сверить буквальное чтение легенды 23 с ответами организаторов по шести скважинам JPG."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from check_new_wells import read_export
from section_export import TEMPLATE
from section_geology import match_hatch, predict_sample_features, sample_model
from section_legend_model import layer_patch_box, legend_swatches
from section_score import ordered_floor_pairs
from section_source import read_sheet, source_path


ATLAS = ROOT / "legend/new_geology.npz"
PROJECT = ROOT / "work/final/floors/sample.json"
OUTPUT = ROOT / "work/hatch_match/sample"

# Заранее указанное соответствие только по формулировкам источников.
# Несколько совместимых групп не свидетельствуют о совпадении детального ответа.
SILT = "Алевриты"
SAND = "Пески, песчаники разнозернистые слабосвязанные"
CRUST = "Коры выветривания пород кристаллического фундамента"
GRANITE = "Граниты средне-, реже мелкозернистые роговообманково-биотитовые и биотитовые"
LEUCO = "Граниты лейкократовые в основном крупнозернистые, часто порфировидные, преимущественно роговообманковые"
RELATED = {
    "Пески разнозернистые слабосвязанные": [SAND],
    "Пески разнозернистые, с прослоями алевритистых": [SAND],
    "Кора выветривания гранитов": [CRUST],
    "Кора выветривания диоритов": [CRUST],
    "Алевриты с фрагментами растительной органики": [SILT],
    "Граниты": [GRANITE, LEUCO],
}


def match_region(image, box):
    left, top, right, bottom = box
    area = image[top:bottom,left:right]
    results = {}
    for key,method in (("symbol","symbols"),("pixel","overlap")):
        match = match_hatch(area,"appendix23",method)
        results[key] = {"name":match.name,"score":round(match.score,5),"margin":round(match.margin,5),
                        "alternative":match.runner_up,"accepted":match.accepted}
    return results


def score(rows, total, key, *, threshold=False):
    scored = [r for r in rows if r["reference_rock"]]
    def proposed(row):
        prediction = row[key]
        if threshold and not prediction["accepted"]:
            return None
        return prediction["name"]
    exact = sum(proposed(r) == r["reference_rock"] for r in scored)
    grouped = sum(proposed(r) in RELATED.get(r["reference_rock"], [r["reference_rock"]]) for r in scored)
    return {"reference":total, "scored_boundaries":len(scored), "proposals":len(rows),
            "named":sum(proposed(r) is not None for r in rows),
            "exact_name_and_boundary":exact, "compatible_group_and_boundary":grouped}


def main(output):
    project = json.loads(PROJECT.read_text(encoding="utf-8"))
    raster = source_path(PROJECT,project)
    image = read_sheet(raster)
    names,_ = legend_swatches("appendix23")
    training = sample_model()
    wells = {w["number"]:w for p in project["profiles"] for w in p["wells"]}
    automatic = read_export(PROJECT.with_suffix(".xlsx"))
    book = load_workbook(TEMPLATE,read_only=True,data_only=True)
    rows = []
    try:
        for sheet_row, row in enumerate(book.active.iter_rows(min_row=2,values_only=True),2):
            number = str(row[0])
            well = wells[number]
            truth = [(row[i],row[i+1]) for i in range(3,39,2) if row[i] is not None]
            predicted = automatic[number]
            pairs = ordered_floor_pairs([z for z,_ in truth],[v["elevation_m"] for v in predicted],.25)
            targets = {j:i for i,j in pairs}
            mask = training["numbers"]==number
            known = predict_sample_features(training["reference_readings"][mask],number,training)
            assert training["names"][mask].tolist()==[r for _,r in truth]
            assert all(r in RELATED or r in names for _,r in truth)
            for mode in ("known","automatic"):
                start = well["mouth_px"][1]
                observations = ([(start+(row[1]-z)*394/50.,i,z,str(known[i])) for i,(z,_) in enumerate(truth)]
                                if mode=="known" else [(v["y_px"],targets.get(j),v["elevation_m"],v["lithology"])
                                                       for j,v in enumerate(predicted)])
                for j,(end,i,observed_z,baseline_name) in enumerate(observations):
                    box = layer_patch_box(image,well,start,end)
                    outcome = match_region(image,box)
                    rows.append({"well":number, "mode":mode, "observed_layer":j+1, "reference_layer":i+1 if i is not None else None,
                                 "xlsx_row":sheet_row, "observed_floor_m":observed_z, "reference_floor_m":truth[i][0] if i is not None else None,
                                 "reference_rock":truth[i][1] if i is not None else None, "region_px":box,
                                 "sample_baseline":baseline_name, **outcome})
                    start=end
    finally:
        book.close()
    def summaries(records):
        total=sum(r["mode"]=="known" for r in records)
        out={}
        for mode in ("known","automatic"):
            subset=[r for r in records if r["mode"]==mode]
            out[mode]={"exact_baseline":sum(r["sample_baseline"]==r["reference_rock"] for r in subset if r["reference_rock"]),
                       "symbol_top1":score(subset,total,"symbol"),"symbol_accepted":score(subset,total,"symbol",threshold=True),
                       "pixel_top1":score(subset,total,"pixel"),"pixel_accepted":score(subset,total,"pixel",threshold=True)}
        return out
    paths=[raster,TEMPLATE,ATLAS,PROJECT,PROJECT.with_suffix(".xlsx"),ROOT/"section_hatch_match.py",ROOT/"section_hatch_overlap.py"]
    report={"legend":"Папка 3.pdf, страница 1, приложение 23. Это приложение указано внизу Разрез_1.jpg.",
            "dataset":"JPG corresponds to profile on page 18 of folder 3. Template matching uses legend swatches only. Sample baseline uses the five other wells of the same JPG.",
            "source_sha256":{p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "tolerance_m":.25, "known_map_pixels_per_50m":394, "rock_groups":RELATED,
            "exact_catalog_answers":sum(r["reference_rock"] in names for r in rows if r["mode"]=="known"),
            "summary":summaries(rows), "wells":{n:summaries([r for r in rows if r["well"]==n]) for n in sorted(wells)},
            "rows":rows}
    output.mkdir(parents=True,exist_ok=True)
    (output/"scores.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report["summary"],ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    cv2.setNumThreads(2)
    main(parser.parse_args().output)

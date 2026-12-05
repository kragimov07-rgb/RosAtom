"""Сравнить две выгрузки, геометрию в полностью размеченных окнах и чтение породы при известных границах."""

import argparse
import csv
import hashlib
import json
from itertools import groupby
from pathlib import Path

import cv2

from check_new_wells import ROOT, marked_elevation, read_export
from check_visual_layers import CASES, evaluate_case
from section_beds import interval_ornament
from section_calibration import apply_profile_calibration, recover_surface_markers
from section_export import export_workbook
from section_geology import automatic_floors, automatic_rock, classify_floors
from section_legend_model import legend_swatches
from section_score import ordered_floor_pairs
from section_source import read_sheet, save_project, source_path
from section_legend_evidence import check_texture_votes
from section_synthetic_model import texture_votes


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(filename):
    with (ROOT/"validation"/filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def changes(pairs):
    return {"total":len(pairs), "before":sum(a for a,b in pairs), "after":sum(b for a,b in pairs),
            "fixed":sum(b and not a for a,b in pairs), "lost":sum(a and not b for a,b in pairs)}


def complete_profile():
    measured = rows("lithology_18108_p24_review.csv")
    bottoms = {r["well"]:r["base_y_px"] for r in measured if r["base_type"]=="забой"}
    names = legend_swatches("appendix13")[0]
    return [dict(number=r["well"], mouth_x_px=r["x_px"], mouth_y_px=r["collar_y_px"], mouth_m=r["collar_elevation_m"],
                 reference_y_px=r["horizon_y_px"], reference_m=r["horizon_elevation_m"],
                 window_top_y_px=r["collar_y_px"], window_bottom_y_px=bottoms[r["well"]],
                 top_y_px=r["top_y_px"], floor_y_px=r["base_y_px"],
                 lithology=names[int(r["legend_index"])] if r["legend_index"] else "")
            for r in measured if r["base_type"]=="контакт"]


def score_windows(workbook, refs):
    output = read_export(workbook)
    window_key = lambda r:(r["number"],float(r["window_top_y_px"]),float(r["window_bottom_y_px"]))
    counts = dict(tp=0, fp=0, fn=0)
    result = []
    for (number,top,bottom), group in groupby(sorted(refs,key=window_key),key=window_key):
        marked = sorted(group,key=lambda r:float(r["floor_y_px"]))
        prediction = sorted((p for p in output.get(number,()) if top <= p["y_px"] <= bottom),key=lambda p:p["y_px"])
        targets = [float(r["floor_y_px"]) for r in marked]
        pairs = ordered_floor_pairs(targets, [p["y_px"] for p in prediction], 2.)
        matched_y = dict(pairs)
        counts["tp"] += len(pairs)
        counts["fn"] += len(marked)-len(pairs)
        counts["fp"] += len(prediction)-len(pairs)
        known_z = [(j,p) for j,p in enumerate(prediction) if p["elevation_m"] is not None]
        heights = [marked_elevation(r,y) for r,y in zip(marked,targets)]
        vertical = dict(ordered_floor_pairs(heights,[p["elevation_m"] for _,p in known_z],.25))
        readings = []
        for i,r in enumerate(marked):
            got = known_z[vertical[i]][1] if i in vertical else None
            stroke = prediction[matched_y[i]] if i in matched_y else None
            readings.append({"y_px":targets[i],"height_m":heights[i], "expected":r["lithology"] or None,
                             "stroke_and_rock":bool(stroke and stroke["lithology"]==r["lithology"])
                             if r["lithology"] else None,
                             "height_match":got, "joint":bool(got and got["lithology"]==r["lithology"])
                             if r["lithology"] else None})
        result.append({"well":number, "window_px":[top,bottom], "predictions":prediction,
                       "matched_y_pairs":pairs,"references":readings})
    tp,fp,fn = counts["tp"],counts["fp"],counts["fn"]
    counts.update(precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.,
                  f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return {"geometry_px":counts,"windows":result}


def fixed_intervals(project_file, refs):
    project = load(project_file)
    wells = {w["number"]:w for profile in project["profiles"] for w in profile["wells"]}
    image = read_sheet(source_path(project_file,project),project.get("pdf_page"),project.get("pdf_max_dim",4500))
    result = []
    for row in refs:
        if not row["lithology"] or not row["top_y_px"]:
            continue
        top, bottom = float(row["top_y_px"]),float(row["floor_y_px"])
        well = wells.get(row["number"])
        if well is None:
            x, collar = float(row["mouth_x_px"]),float(row["mouth_y_px"])
            well = {"mouth_px":[x,collar], "bottom_px":[x,bottom]}
        patch, _ = interval_ornament(image,well,top,bottom)
        raw = texture_votes(patch, project["legend"])
        checked, evidence = check_texture_votes(patch,project["legend"],raw)
        result.append({"well":row["number"],"top_y_px":top,"floor_y_px":bottom,"reference":row["lithology"],
                       "before":max(raw,key=raw.get,default=None),"after":max(checked,key=checked.get,default=None),
                       "signs":evidence, "recognized_stem":row["number"] in wells})
    return result


def upper_intervals(refs):
    intervals = []
    for _, group in groupby(sorted(refs,key=lambda r:(r["number"],float(r["floor_y_px"]))),key=lambda r:r["number"]):
        previous = None
        for r in group:
            intervals.append(dict(r, top_y_px=r["mouth_y_px"] if previous is None else previous))
            previous = r["floor_y_px"]
    return intervals


def rock_changes(intervals):
    return changes([(r["before"]==r["reference"],r["after"]==r["reference"]) for r in intervals])


def regenerate(folder):
    """Зафиксировать положение стволов и OCR, повторив обе стадии интерпретации по исходному растру."""
    out = folder/"after"
    out.mkdir(exist_ok=True,parents=True)
    holdouts = load(folder/"manifest.json")["holdouts"]
    ocr = None
    for case in (*CASES,"18108_p24",*holdouts,"demo_plan"):
        previous = folder/"before" if case in holdouts else ROOT/"work/classifier_fix"
        path = previous/(case+".json")
        project = load(path)
        source = source_path(path,project)
        image = read_sheet(source,project.get("pdf_page"),project.get("pdf_max_dim",4500))
        for profile in project["profiles"]:
            wells = profile["wells"]
            if recover_surface_markers(wells,image):
                if ocr is None:
                    from rapidocr_onnxruntime import RapidOCR
                    ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
                apply_profile_calibration(wells,image,ocr,profile["bounds_px"],read_horizons=True)
            for well in profile["wells"]:
                if any(not automatic_rock(c) for c in well.get("contacts",[])):
                    raise ValueError(f"{path.name}, скважина {well['number']}: в контрольном проекте есть ручные слои")
                floors = automatic_floors(image,well,project["legend"])
                well["contacts"] = classify_floors(image,well,floors,project["legend"],
                                                   project["rock_method"],profile.get("vertical_m_per_px"))
        project["image"] = str(source.resolve())
        save_project(project,out/path.name)
        if case!="demo_plan":
            export_workbook(project,out/(case+".xlsx"))
        print(case,flush=True)


def main(folder):
    manifest = load(folder/"manifest.json")
    assert all(digest(ROOT/"legend"/name)==value for name,value in manifest["weights_before"].items())
    assert all(digest(ROOT/name)==value for name,value in manifest["code_evaluated"].items())
    previous = ROOT/"work/classifier_fix"
    current = folder/"after"
    result = {"tolerance_px":2,"tolerance_m":.25,"partial_sheets":{}}
    for case in CASES:
        a = evaluate_case(previous,case)
        b = evaluate_case(current,case)
        key = "matched_floor_and_rock"
        result["partial_sheets"][case] = {
            "joint":changes([(x["automatic"][key],y["automatic"][key]) for x,y in zip(a["contacts"],b["contacts"],strict=True)]),
            "before":a["automatic"],"after":b["automatic"],"after_rows":b["contacts"],
            "excel_sha256":{"before":digest(previous/(case+".xlsx")),"after":digest(current/(case+".xlsx"))},
        }
        if case in ("sample","17905_p11","17905_p12","17905_p14"):
            refs = rows(CASES[case][3])
            if case=="17905_p14":
                refs += rows("lithology_17905_p14_intersection.csv")
            intervals = fixed_intervals(current/(case+".json"),upper_intervals(refs))
            result["partial_sheets"][case].update(fixed_intervals=rock_changes(intervals),interval_predictions=intervals)
    window_cases = [("18108_p24",complete_profile(),previous)]
    for case, held in manifest["holdouts"].items():
        assert digest(ROOT/held["reference"])==held["reference_sha256"]
        window_cases.append((case,rows(Path(held["reference"]).name),folder/"before"))
    for case,refs,baseline in window_cases:
        before, after = baseline/(case+".json"),current/(case+".json")
        if case in manifest["holdouts"]:
            held = manifest["holdouts"][case]
            assert digest(before)==held["baseline_project_sha256"]
            assert digest(before.with_suffix(".xlsx"))==held["baseline_excel_sha256"]
        for path in (before,after):
            p=load(path)
            if case in manifest["holdouts"]:
                held = manifest["holdouts"][case]
                assert (p["pdf_page"],p["pdf_max_dim"],p["profiles"][0]["bounds_px"])==(held["page"],held["pdf_max_dim"],held["profile"])
                assert digest(source_path(path,p))==held["source_sha256"]
            else:
                assert p["pdf_page"]==24 and p["image_size_px"]==[4030,1744] and p["legend"]=="appendix13"
        old,new = (score_windows(path.with_suffix(".xlsx"),refs) for path in (before,after))
        interval = fixed_intervals(after,refs)
        joint = lambda r:[c["joint"] for w in r["windows"] for c in w["references"] if c["joint"] is not None]
        height = lambda r:[c["height_match"] is not None for w in r["windows"] for c in w["references"]]
        stroke = lambda r:[c["stroke_and_rock"] for w in r["windows"] for c in w["references"] if c["stroke_and_rock"] is not None]
        result[case] = {"before":old,"after":new, "joint":changes(list(zip(joint(old),joint(new),strict=True))),
                        "height":changes(list(zip(height(old),height(new),strict=True))),
                        "stroke_and_rock":changes(list(zip(stroke(old),stroke(new),strict=True))),
                        "fixed_intervals":rock_changes(interval),
                        "interval_predictions":interval}
    a,b = (load(path/"regions/fields.json") for path in (previous,folder))
    pairs = []
    for x,y in zip(a["rows"],b["rows"],strict=True):
        assert {k:v for k,v in x.items() if k!="synthetic"}=={k:v for k,v in y.items() if k!="synthetic"}
        pairs.append((x["synthetic"]==x["reference"],y["synthetic"]==y["reference"]))
    result["field_crops"] = changes(pairs)
    (folder/"scores.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for key,_,_ in window_cases:
        print(key,result[key]["before"]["geometry_px"],result[key]["after"]["geometry_px"],result[key]["joint"])
    print("Контрольные участки",result["field_crops"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=ROOT/"work/inference_review")
    parser.add_argument("--regenerate", action="store_true",help="Снова вычислить границы и породы по тем же скважинам")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.regenerate:
        regenerate(args.folder.resolve())
    main(args.folder.resolve())

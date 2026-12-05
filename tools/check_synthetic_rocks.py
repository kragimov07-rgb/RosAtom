"""Сверка переобученной текстурной модели на реальных архивных листах и учебном JPG."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from train_legend_model import ROOT, SOURCES, MODEL_PATH, field_examples, read_rows
from check_lithology_holdout import report as holdout_baseline
from section_legend_model import layer_patch_box, model, predict
from section_source import read_sheet, source_path


WEIGHTS = ROOT / "legend/synthetic_texture.npz"
HOLDOUT_PROJECT = ROOT / "work/final/floors/18118_p14.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paired_results(rows):
    paired = [r for r in rows if r["reference"] is not None and r["matched_floor"]]
    original_hits = [r["reference"] == r["original"] for r in paired]
    trained_hits = [r["reference"] == r["synthetic"] for r in paired]
    return {
        "paired": len(paired),
        "original_correct": sum(original_hits),
        "synthetic_correct": sum(trained_hits),
        "both_correct": sum(a and b for a,b in zip(original_hits,trained_hits)),
        "both_wrong": sum(not a and not b for a,b in zip(original_hits,trained_hits)),
        "fixed_by_synthetic": sum(not a and b for a,b in zip(original_hits,trained_hits)),
        "lost_by_synthetic": sum(a and not b for a,b in zip(original_hits,trained_hits)),
        "synthetic_named_among_paired": sum(r["synthetic"] is not None for r in paired),
    }


def assert_disjoint(test_pages, training_pages, legends):
    overlap = test_pages & (training_pages | legends)
    if overlap:
        raise ValueError(f"Контрольный лист встречается в обучении или содержит использованную легенду: {sorted(overlap)}")


def fields_report(predict_synthetic, training_pages, legends, sources):
    regions = [r for file in ("folder3_regions.csv","numbered_regions.csv")
               for r in read_rows(file) if r["split"] == "test"]
    regions.extend(read_rows("new_geology_field_boxes.csv"))
    regions.extend(read_rows("lithology_extra_regions.csv"))
    test_pages = {f"{r['source']}/{int(r['page'])}" for r in regions}
    original = model()
    assert_disjoint(test_pages, training_pages | set(original["training_pages"]), legends)
    key_by_source = {source:key for key,source in SOURCES.items()}
    records = []
    for image, row in field_examples(regions,sources):
        key = key_by_source[row["source"]]
        records.append(dict(row, reference=row["lithology"], matched_floor=True,
                            original=predict(image,key,original), synthetic=predict_synthetic(image,key)))
    per_source = {source:paired_results([r for r in records if r["source"] == source]) for source in sorted(key_by_source)}
    return {"regions":len(regions), "sources":len(per_source), "unique_names":len({r["reference"] for r in records}),
            "pages":sorted(test_pages), "training_pages":sorted(training_pages), "summary":paired_results(records),
            "per_source":per_source, "baseline_sha256":digest(MODEL_PATH), "rows":records}


def holdout_report(predict_synthetic, training_pages, legends):
    assert_disjoint({"18118/14"},training_pages,legends)
    project = read_json(HOLDOUT_PROJECT)
    baseline = holdout_baseline(HOLDOUT_PROJECT,HOLDOUT_PROJECT.with_suffix(".xlsx"))
    pdf = source_path(HOLDOUT_PROJECT,project)
    image = read_sheet(pdf,project["pdf_page"],project["pdf_max_dim"])
    proposals = {}
    for profile in project["profiles"]:
        for well in profile["wells"]:
            start = well["mouth_px"][1]
            for index,contact in enumerate(sorted(well["contacts"],key=lambda c:c["y"]),1):
                floor = contact["y"]
                left, top, right, bottom = layer_patch_box(image,well,start,floor)
                proposals[well["number"],index] = {
                    "y_px":floor, "region_px":[left,top,right,bottom],
                    "synthetic":predict_synthetic(image[top:bottom,left:right],project["legend"]),
                }
                start = floor
    records = []
    for ref in baseline["contacts"]:
        match = ref["automatic"]
        info = match["closest"] if match["matched_floor"] else None
        row = dict(number=ref["number"], reference_y_px=ref["reference_y_px"],
                   reference_elevation_m=ref["reference_elevation_m"], reference=ref["reference_lithology"],
                   matched_floor=bool(info), original=None, synthetic=None)
        if info:
            proposal = proposals[ref["number"],info["layer"]]
            if proposal["y_px"] != info["y_px"]:
                raise ValueError("JSON и контрольная выгрузка расположили подошву на разных строках растра")
            row.update(proposal, original=info["lithology"], observed_elevation_m=info["elevation_m"])
        records.append(row)
    return {"source":"18118.pdf", "page":project["pdf_page"], "source_sha256":baseline["source_sha256"],
            "profile_bounds":baseline["area_px"], "tolerance_m":baseline["tolerance_m"],
            "reference_count":len(records), "proposed_count":len(proposals), "summary":paired_results(records), "rows":records}


def main(output, sets):
    from section_synthetic_model import predict_synthetic
    cv2.setNumThreads(2)
    with np.load(WEIGHTS,allow_pickle=False) as artifact:
        training_pages = set(artifact["training_pages"].tolist())
    sources = read_json(ROOT/"validation/new_geology_sources.json")
    legends = {f"{key}/{info['legend_page']}" for key,info in sources.items()}
    output.mkdir(parents=True,exist_ok=True)
    signature = digest(WEIGHTS)
    for name in sets:
        if name == "fields":
            report = fields_report(predict_synthetic,training_pages,legends,sources)
        elif name == "sample":
            from check_visual_layers import evaluate_case
            assert_disjoint({"folder3/18"},training_pages,legends)
            report = evaluate_case(ROOT/"work/classifier_fix","sample")
            report["summary"] = report["automatic"]
        else:
            report = holdout_report(predict_synthetic,training_pages,legends)
        report["weights_sha256"] = signature
        (output/f"{name}.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        print(name, report["summary"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"work/classifier_fix/regions")
    parser.add_argument("--sets",nargs="+",choices=("fields","sample","holdout"),default=("fields","holdout"))
    args = parser.parse_args()
    main(args.output,args.sets)

"""Сравнить методы на одних и тех же вручную указанных участках архивных разрезов."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from train_legend_model import ROOT, SOURCES, MODEL_PATH, field_examples, read_rows
from section_geology import match_hatch
from section_hatch_overlap import overlap_match, overlap_scores
from section_legend_model import model, predict


def evaluate(output):
    sources = json.loads((ROOT / "validation/new_geology_sources.json").read_text(encoding="utf-8"))
    keys = {source: key for key,source in SOURCES.items()}
    fields = [r for f in ("folder3_regions.csv","numbered_regions.csv") for r in read_rows(f) if r["split"]=="test"]
    fields += read_rows("new_geology_field_boxes.csv") + read_rows("lithology_extra_regions.csv")
    trained = model()
    details = []
    for image, row in field_examples(fields, sources):
        source, page, expected = row["source"], int(row["page"]), row["lithology"]
        if f"{source}/{page}" in trained["training_pages"] or page == sources[source]["legend_page"]:
            raise ValueError(f"Контрольный фрагмент на обучающем листе {source}/{page}")
        key = keys[source]
        scores = overlap_scores(image, key)
        choices = {"symbols":match_hatch(image,key,"symbols"), "overlap":overlap_match(scores)}
        result = dict(row, model=predict(image,key,trained), pixel_classes_above_40=sum(s >= .4 for s in scores.values()))
        for method,match in choices.items():
            result[method] = {"candidate":match.name, "alternative":match.runner_up,
                              "score":round(match.score,5), "margin":round(match.margin,5),
                              "accepted":match.accepted, "correct":expected==match.name}
        details.append(result)
    stats = {"model":{"correct":sum(r["model"]==r["lithology"] for r in details),
                      "named":sum(r["model"] is not None for r in details)}}
    for method in ("symbols","overlap"):
        answers = [r[method] for r in details]
        stats[method] = {"correct_first_choice":sum(r["correct"] for r in answers),
                         "named":sum(r["accepted"] for r in answers),
                         "correct":sum(r["accepted"] and r["correct"] for r in answers)}
    paths = [MODEL_PATH, ROOT/"legend/new_geology.npz", ROOT/"section_hatch_match.py", ROOT/"section_hatch_overlap.py"]
    report = {"regions":len(fields),"pages":len({(r["source"],r["page"]) for r in fields}),
              "archives":len(keys),"classes":len({r["lithology"] for r in fields}),"methods":stats,
              "two_or_more_pixel_classes_above_40":sum(r["pixel_classes_above_40"]>1 for r in details),
              "sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},"rows":details}
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(stats)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"work/hatch_match/fields.json")
    cv2.setNumThreads(2)
    evaluate(parser.parse_args().output)

"""Воспроизвести результаты распознавания на листах трёх архивов и учебном JPG."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from check_numeric_labels import report


def save_ocr_scores(output, results):
    (output/"scores.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    totals = {key:sum(row[key] for row in results) for key in
              ("reference_wells","missed_wells","extra_wells","fields","exact","symbols","edits")}
    totals["accuracy"] = max(0,1-totals["edits"]/totals["symbols"]) if totals["symbols"] else None
    summary = {"sheets":[row["sheet"] for row in results], "total":totals}
    independent = output/"part3_p27.json"
    if independent.is_file():
        # 7307 повторно показана на тренировочном профиле стр.7 и на контрольном стр.27.
        project = json.loads(independent.read_text(encoding="utf-8"))
        summary["part3_p27_without_7307"] = report("part3_p27",project,exclude_wells=("7307",))
    (output/"ocr_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")


def register_demo(output):
    from section_source import save_project, source_path
    original = output/"part1_p01.json"
    project = json.loads(original.read_text(encoding="utf-8"))
    plan = json.loads((ROOT/"validation/part1_plan_points.json").read_text(encoding="utf-8"))
    if project["image_size_px"] != plan["image_size_px"] or project.get("pdf_page") != 1:
        raise ValueError("Разметка плана относится к другому растру.")
    project["image"] = str(source_path(original, project))
    ruler = plan["ruler"]
    for profile in project["profiles"]:
        profile.update(plan_ruler=ruler,horizontal_m_per_px=ruler["metres"]/math.dist(*ruler["points"]))
        for well in profile["wells"]:
            if well["number"] in plan["wells"]:
                well["plan_px"] = plan["wells"][well["number"]]
    save_project(project, output/"demo_plan.json")


def validation_cases():
    return [
        ("sample", ROOT/"Разрез_1.jpg", ["--legend","auto"], []),
        ("part1_p01", ROOT/"полная 1 папка .pdf", ["--page","1","--max-dim","4497","--legend","appendix10"],
         [(180,85,3100,920),(130,980,4310,1900),(240,2100,3430,3120)]),
        ("part2_p03", ROOT/"папка 2.pdf", ["--page","3","--max-dim","4200"], [(60,60,4100,1400)]),
        ("part2_p07", ROOT/"папка 2.pdf", ["--page","7","--max-dim","4200"], [(25,130,4180,1550)]),
        ("part3_p30", ROOT/"Папка 3.pdf", ["--page","30","--max-dim","4500"], [(40,75,3000,1720)]),
        ("part3_p07", ROOT/"Папка 3.pdf", ["--page","7","--max-dim","4500"], [(25,60,4270,1880)]),
        ("part3_p27", ROOT/"Папка 3.pdf", ["--page","27","--max-dim","4500"], [(35,70,3520,1800)]),
    ]


def main(output, only=None, score_only=False):
    output.mkdir(parents=True,exist_ok=True)
    cases = validation_cases()
    for name,raster,options,areas in cases:
        if score_only or only and name!=only:
            continue
        project=output/(name+".json")
        command=[sys.executable,str(ROOT/"section_cli.py"),"detect",str(raster),str(project),
                 "--overlay",str(output/(name+"_overlay.png")),"--xlsx",str(output/(name+".xlsx")),*options]
        for area in areas:
            command.extend(["--profile",*map(str,area)])
        subprocess.run(command,check=True)
    results=[]
    for name,*_ in cases:
        project = output/(name+".json")
        if only and not project.is_file():
            continue
        result=report(name,json.loads(project.read_text(encoding="utf-8")))
        results.append(result)
        print(result,flush=True)
    save_ocr_scores(output, results)
    if only in (None,"part1_p01") and (output/"part1_p01.json").is_file():
        register_demo(output)
    if only in (None,"sample") and (output/"sample.json").is_file():
        from check_new_wells import score_contacts
        import csv
        with (ROOT/"validation/lithology_sample_visual.csv").open(encoding="utf-8",newline="") as stream:
            references = list(csv.DictReader(stream))
        lithology = score_contacts(json.loads((output/"sample.json").read_text(encoding="utf-8")),
                                  output/"sample.xlsx",references)
        print(lithology, flush=True)
        (output/"lithology.json").write_text(json.dumps(lithology,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--only", choices=[name for name, *_ in validation_cases()])
    parser.add_argument("--score-only", action="store_true", help="Заново посчитать метрики по готовым JSON")
    args=parser.parse_args()
    main(args.output.resolve(), args.only, args.score_only)

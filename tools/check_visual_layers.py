"""Сверить строки обычной выгрузки XLSX с подошвами и легендами на чертежах."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from check_new_wells import ROOT, score_contacts
from check_profile_18108 import report as profile_review
from section_source import source_path


CASES = {
    "sample": ("Разрез_1.jpg",None,"appendix23","lithology_sample_visual.csv","work/final/floors/sample.xlsx"),
    "17905_p11": ("17905.pdf",11,"appendix30","new_geology_well_contacts.csv","work/final/floors/17905_p11.xlsx"),
    "17905_p12": ("17905.pdf",12,"appendix30","lithology_17905_p12.csv",None),
    "17905_p14": ("17905.pdf",14,"appendix30","lithology_17905_p14.csv","deliverables/Nedra-Windows-x64/пере.xlsx"),
    "18118_p14": ("18118.pdf",14,"appendix9","lithology_18118_p14.csv","work/final/floors/18118_p14.xlsx"),
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def evaluate_case(folder,key):
    source,page,legend,reference,previous = CASES[key]
    project_file = folder/(key+".json")
    project = json.loads(project_file.read_text(encoding="utf-8-sig"))
    raster = source_path(project_file,project)
    if (checksum(raster)!=checksum(ROOT/source) or project.get("pdf_page")!=page or project.get("legend")!=legend):
        raise ValueError(f"{key}: проверьте исходник, страницу и легенду")
    reference_file = ROOT/"validation"/reference
    with reference_file.open(encoding="utf-8",newline="") as stream:
        refs = list(csv.DictReader(stream))
    result = score_contacts(project,project_file.with_suffix(".xlsx"),refs)
    result["source_sha256"] = checksum(raster)
    result["reference_file"] = reference
    result["reference_sha256"] = checksum(reference_file)
    result["reference_origin"] = "Визуальное чтение рисунка и легенды, без независимой подписи геолога"
    if previous and (ROOT/previous).is_file():
        old = score_contacts({"profiles":[]},ROOT/previous,refs)
        result["previous_export"] = dict(path=previous, sha256=checksum(ROOT/previous),
                                         rows=old["workbook_layers"],**old["automatic"])
    if key=="17905_p14":
        printed = {"7929":162.0,"7928":181.0,"7930":192.9,"7931":194.7,"7932":186.0}
        wells = {w["number"]: w for profile in project["profiles"] for w in profile["wells"]}
        result["printed_depths_m"] = {n:{"printed":v,"recognized":wells.get(n,{}).get("depth_m")}
                                      for n,v in printed.items()}
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=ROOT/"work/classifier_fix")
    folder = parser.parse_args().folder
    results = {key:evaluate_case(folder,key) for key in CASES}
    for key,result in results.items():
        print(key,result["automatic"],flush=True)
    p = folder/"18108_p24.json"
    results["18108_p24"] = profile_review(p,p.with_suffix(".xlsx"))
    (folder/"scores.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

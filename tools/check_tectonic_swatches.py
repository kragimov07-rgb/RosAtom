"""Проверка наложения дробления на неизменных образцах приложения 17."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from section_legend_model import legend_swatches
from section_synthetic_model import MODEL_PATH, predict_synthetic
from section_tectonics import BRECCIA, clean_tectonic_patch, detect_tectonics

KEY = "appendix17"
WINDOWS = ((280,180),(96,48),(180,30))
WELL = {"mouth_px":[240,20], "bottom_px":[240,312]}


def add_belt(plain):
    decorated = plain.copy()
    def edge(y):
        return round(240-17-.365*(y-168))
    for y in range(0,336,27):
        for dx in (0,34):
            cv2.line(decorated,(edge(y)+dx,y),(edge(y+17)+dx,y+17),(35,35,35),2,cv2.LINE_AA)
        for dx,dy in ((9,4),(24,17)):
            x = edge(y+dy)+dx
            sign = np.int32([[x-3,y+dy+3],[x,y+dy-3],[x+3,y+dy+3]])
            cv2.polylines(decorated,[sign],True,(90,90,90),1,cv2.LINE_AA)
    return decorated


def alternate_belt(plain):
    """Полоса противоположного наклона, с другим шагом и шириной."""
    decorated=plain.copy()
    def edge(y):
        return round(250-23+.53*(y-154))
    for y in range(9,decorated.shape[0],22):
        for dx in (0,46):
            cv2.line(decorated,(edge(y)+dx,y),(edge(y+13)+dx,y+13),(48,48,48),2,cv2.LINE_AA)
        for x,dy in ((edge(y+3)+12,0),(edge(y+14)+30,11)):
            triangle=np.int32([[x-4,y+dy+6],[x,y+dy-2],[x+5,y+dy+6]])
            cv2.polylines(decorated,[triangle],True,(104,104,104),1,cv2.LINE_AA)
    return decorated


def scores(rows):
    methods = ("plain","plain_checked","overlaid","corrected")
    return {"windows":len(rows),
            **{key:sum(r[key]==r["expected"] for r in rows) for key in methods},
            "fixed":sum(r["corrected"]==r["expected"]!=r["overlaid"] for r in rows),
            "lost":sum(r["overlaid"]==r["expected"]!=r["corrected"] for r in rows)}


def evaluate():
    rows = []
    alternate = []
    names, swatches = legend_swatches(KEY)
    for index,(name,swatch) in enumerate(zip(names,swatches,strict=True)):
        plain = np.tile(swatch,(7,5,1))
        decorated = add_belt(plain)
        clean_findings = detect_tectonics(plain,WELL,KEY)
        zones = detect_tectonics(decorated,WELL,KEY)
        alternate.append({"legend_index":index,"expected_host":str(name),
                          "zones":[z["name"] for z in detect_tectonics(alternate_belt(plain),
                                  {"mouth_px":[250,20],"bottom_px":[250,310]},KEY)]})
        for w,h in WINDOWS:
            x,y = 240-w//2,168-h//2
            box = [x,y,x+w,y+h]
            bare = plain[y:y+h,x:x+w]
            mixed = decorated[y:y+h,x:x+w]
            host, actual = clean_tectonic_patch(mixed,box,zones,return_box=True)
            plain_host = clean_tectonic_patch(bare,box,clean_findings)
            simple = predict_synthetic(bare,KEY)
            overlaid = predict_synthetic(mixed,KEY)
            rows.append(dict(legend_index=index,expected=str(name),width=w,height=h,region_px=box,
                             host_region_px=actual,tectonics=[z["name"] for z in zones],
                             false_zones_on_plain=[z["name"] for z in clean_findings],
                             plain=simple,plain_checked=(simple if bare is plain_host else predict_synthetic(plain_host,KEY)),
                             overlaid=overlaid,corrected=(overlaid if host is mixed else predict_synthetic(host,KEY))))
    selected=[r for r in rows if r["legend_index"] in (0,6)]
    fields=rows[::len(WINDOWS)]
    return {"source":"17363.pdf, страница 2, приложение 17",
            "method":"Повторение оригинальных образцов 7×5 до 480×336 и одна нарисованная полоса дробления. Шаг 27 px, размер треугольника 7×7 px, расстояние между бортами 34 px, наклон dx/dy = −0.365. Ось x=240. Окна центрированы в [240,168].",
            "limitations":"Синтетическое наложение. Окна одного образца перекрываются. Основная геометрия применялась в диагностике. Дополнительно одна полоса другого наклона и размера на каждом из тех же 27 фонов проверяет чувствительность к геометрии, но не заменяет проверку на новых разрезах.",
            "weights_sha256":hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
            "sand_and_tuff":scores(selected),
            "other_swatches":scores([r for r in rows if r["legend_index"] not in (0,6)]),
            "all":scores(rows),
            "belts":{"fields":len(fields),"crushing_identified":sum(BRECCIA in r["tectonics"] for r in fields),
                     "wrong_type_only":sum(bool(r["tectonics"]) and BRECCIA not in r["tectonics"] for r in fields),
                     "false_on_plain":sum(bool(r["false_zones_on_plain"]) for r in fields)},
            "alternate_geometry":{"fields":len(alternate),
                                  "crushing_identified":sum(BRECCIA in r["zones"] for r in alternate),
                                  "wrong_type_only":sum(bool(r["zones"]) and BRECCIA not in r["zones"] for r in alternate),
                                  "rows":alternate},
            "rows":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"work/overlay_review/tectonic_swatch_check.json")
    out=parser.parse_args().out
    result=evaluate()
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(result["sand_and_tuff"],result["other_swatches"],result["all"])

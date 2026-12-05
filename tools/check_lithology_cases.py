"""Проверка чтения у настоящего ствола с фиксированной геометрией и каталог ошибок."""

import argparse
import json
import sys
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from openpyxl import load_workbook
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from check_lithology_reading import multi, original
from check_new_wells import check
from sample_catalog import evaluate
from section_export import TEMPLATE, export_workbook, measure_well
from section_geology import LEGEND, sample_catalog
from section_legend_model import SOURCES, model
from section_source import read_sheet


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def well_cases(output):
    original_project=load(ROOT/"deliverables/validation/17905_p11.json")
    image=read_sheet(ROOT/"17905.pdf",11,3909)
    reports={}
    for label,method in [("single",original),("multi",multi)]:
        start=time.perf_counter()
        project=deepcopy(original_project)
        for profile in project["profiles"]:
            for well in profile["wells"]:
                x1,head=well["mouth_px"]
                x2,toe=well["bottom_px"]
                top=head
                for contact in well["contacts"]:
                    end=contact["y"]
                    x=round(x1+(x2-x1)*((top+end)/2-head)/(toe-head))
                    contact["lithology"]=method(image,x,top,end,"appendix30")
                    top=end
        seconds=time.perf_counter()-start
        book=output/("17905_"+label+".xlsx")
        export_workbook(project,book)
        report=check(project,book)
        report["seconds_lithology_only"]=round(seconds,3)
        reports[label]=report
    save(output/"well_reading.json",reports)
    return reports


def confusion(rows,field):
    pairs=Counter((r["lithology"],r[field]) for r in rows if r[field]!=r["lithology"])
    return [{"reference":a,"predicted":b,"count":n} for (a,b),n in pairs.most_common()]


def sample_experiment(output):
    """Та же метрика kNN, тот же сигнал каротажа. Меняем только чтение штриховки."""
    from unittest.mock import patch
    import section_geology as geology
    from sample_catalog import train_models
    from section_score import compare_layers

    original_features=geology.interval_features
    def bilateral(image,well,start,end,scale):
        baseline=original_features(image,well,start,end,scale)
        x1,y1=well["mouth_px"]; x2,y2=well["bottom_px"]
        mid=(start+end)/2; radius=max(1,(end-start)*.40)
        x=round(x1+(x2-x1)*(mid-y1)/(y2-y1))
        a=min(image.shape[0]-1,max(0,round(mid-radius)))
        b=min(image.shape[0],max(a+1,round(mid+radius)+1))
        parts=[region for region in [image[a:b,max(0,x-120):max(0,x-3)],image[a:b,x+3:x+120]] if region.size]
        if parts:
            averaged=np.mean([geology.hatch_features(region) for region in parts],axis=0)
            baseline[:len(averaged)]=averaged
        return baseline

    project=load(ROOT/"deliverables/validation/sample.json")
    wells={str(w["number"]):w for p in project["profiles"] for w in p["wells"]}
    image=read_sheet(TEMPLATE.with_suffix(".jpg"))
    book=load_workbook(TEMPLATE,read_only=True,data_only=True)
    try:
        rows={str(row[0]):[(row[i],row[i+1]) for i in range(3,39,2) if row[i] is not None]
              for row in book.active.iter_rows(min_row=2,values_only=True)}
    finally:
        book.close()
    report={}
    for label,method in [("single",original_features),("bilateral",bilateral)]:
        start=time.perf_counter()
        names=[]; numbers=[]; vectors=[]
        with patch.object(geology,"interval_features",method):
            for number,truth in rows.items():
                w=wells[number]
                head_y=w["mouth_px"][1]; previous=head_y
                for elevation,rock in truth:
                    y=head_y+(w["elevation_m"]-elevation)*394/50
                    vectors.append(geology.sample_features(image,w,previous,y))
                    names.append(rock); numbers.append(number)
                    previous=y
            names=np.asarray(names); numbers=np.asarray(numbers); vectors=np.stack(vectors)
            fit=train_models(vectors,names,numbers)
            per_well={}
            for number,truth in rows.items():
                selected=numbers==number
                pred=geology.predict_sample_features(vectors[selected],number,fit)
                w=deepcopy(wells[number])
                previous=w["mouth_px"][1]; auto=[]
                for contact in w["contacts"]:
                    end=contact["y"]
                    auto.append(geology.sample_features(image,w,previous,end))
                    previous=end
                for contact,rock in zip(w["contacts"],geology.predict_sample_features(np.stack(auto),number,fit)):
                    contact["lithology"]=str(rock)
                matched,hit,extra=compare_layers(truth,measure_well(w,None)[-1],.25)
                per_well[number]=dict(known=int((pred==names[selected]).sum()),total=len(truth),matched=matched,joint=hit,extra=extra)
        report[label]={"wells":per_well,"total":{k:sum(r[k] for r in per_well.values()) for k in next(iter(per_well.values()))},
                       "seconds_with_refitting":round(time.perf_counter()-start,3)}
    save(output/"sample_reading.json",report)
    return report


def errors(output,held):
    project=load(ROOT/"deliverables/validation/sample.json")
    sample_score=evaluate(project,.25)
    save(output/"sample_fixed_geometry.json",sample_score)
    # Один фактический пропуск в рабочем JPG, независимо от наименования породы.
    missed=None
    book=load_workbook(TEMPLATE,read_only=True,data_only=True)
    wells={str(w["number"]):w for p in project["profiles"] for w in p["wells"]}
    try:
        for row in book.active.iter_rows(min_row=2,values_only=True):
            number=str(row[0]); well=wells[number]
            head=well["elevation_m"]; yhead=well["mouth_px"][1]
            *_,scale,layers=measure_well(well,None)
            for col in range(3,39,2):
                elevation,name=row[col:col+2]
                if elevation is None: continue
                distance,nearest_z,_,nearest_x,nearest_y=min((abs(z-elevation),z,n,x,y) for z,n,x,y in layers if z is not None)
                if distance>.75:
                    missed={"source":TEMPLATE.with_suffix(".jpg").name,"number":number,"reference_m":elevation,
                            "reference_name":name,"closest_predicted_m":nearest_z,"absolute_error_m":round(distance,3),
                            "reference_y":round(yhead+(head-elevation)/scale),"prediction_y":round(nearest_y),"x":round(nearest_x)}
                    break
            if missed: break
    finally:
        book.close()
    image=read_sheet(ROOT/missed["source"])
    x=missed["x"]; t=min(missed["reference_y"],missed["prediction_y"])-35
    b=max(missed["reference_y"],missed["prediction_y"])+35
    crop=Image.fromarray(image[t:b,x-115:x+116,::-1].copy())
    draw=ImageDraw.Draw(crop)
    for key,color in (("reference_y","#16864b"),("prediction_y","#aa265c")):
        y=missed[key]-t
        draw.line((0,y,48,y),fill=color,width=3)
        draw.line((183,y,230,y),fill=color,width=3)
    crop.save(output/"missing_boundary.png")
    wrong_area=next(r for r in held if r["single"]!=r["lithology"] and r["oracle"]==r["lithology"])
    wrong_rock=next(r for r in held if r["oracle"]!=r["lithology"])
    manifest=load(ROOT/"validation/new_geology_sources.json")
    from axcore.pdf import open_archive
    for filename,row in [("sampling_region",wrong_area),("misclassified_rock",wrong_rock)]:
        archive=open_archive(ROOT/manifest[row["source"]]["filenames"][0])
        pg=int(row["page"])-1; im=archive.page_image(pg,4500)
        factor=im.width/int(row.get("reference_width") or archive.page_size(pg)[0])
        box=[round(int(row[k])*factor) for k in ("left","top","right","bottom")]
        x,t,b=row["x_px"],row["top_px"],row["bottom_px"]
        a=int(max(0,min(box[0],x-190)-12)); c=int(min(im.width,max(box[2],x+4)+12))
        y0=max(0,t-20); y1=min(im.height,b+21)
        core=im.crop((a,y0,c,y1))
        draw=ImageDraw.Draw(core)
        draw.rectangle((box[0]-a,t-y0,box[2]-a,b-y0),outline="#16864b",width=2)
        if filename=="sampling_region":
            margin=min(4,(b-t)*.2)
            draw.rectangle((max(0,x-190)-a,round(t+margin)-y0,x-4-a,round(b-margin)-y0),
                           outline="#aa265c",width=2)
        core.save(output/(filename+".png"))
    save(output/"errors.json",{"missing_boundary":missed,"one_sided_region":wrong_area,"oracle_misclassified":wrong_rock,
                              "images":"На JPG зелёные метки обозначают эталон, малиновые — ближайший прогноз. На PDF зелёная рамка показывает ручную разметку, малиновая — одностороннее чтение около оси в центре."})


def main(output):
    held=load(output/"held_out.json")["rows"]
    errors(output,held)
    known=load(output/"before/known_regions_reproduced.json")["rows"]
    data=model()
    archive_classes={str(n) for key in SOURCES for n in data[key+"_names"]}
    legacy=set(LEGEND.read_text(encoding="utf-8").splitlines())
    sample=set(sample_catalog()[0])
    ref={(r["source"],r["lithology"]) for r in known}
    classes={"legend_entries":sum(len(data[k+"_names"]) for k in SOURCES),"archive_output_names":len(archive_classes),
             "all_catalog_entries":sum(len(data[k+"_names"]) for k in SOURCES)+len(legacy)+len(sample),
             "all_output_names":len(archive_classes|legacy|sample),"appendix10_names":len(legacy),"sample_names":len(sample),
             "known_region_control_names":len({n for _,n in ref}),"known_region_control_archive_class_pairs":len(ref),
             "known_region_names_with_at_least_one_hit":len({r["lithology"] for r in known if r["correct"]}),
             "oracle_confusion":confusion(known,"predicted"),"single_confusion":confusion(held,"single"),"multi_confusion":confusion(held,"multi")}
    save(output/"classes_and_confusion.json",classes)
    manifest=load(ROOT/"validation/new_geology_sources.json")
    references={}
    for key,source in SOURCES.items():
        m=manifest[source]
        for name in data[key+"_names"]:
            references.setdefault(str(name),[]).append({"catalog":key,"source":m["filenames"][0],"page":m["legend_page"]})
    for name in legacy:
        references.setdefault(name,[]).append({"catalog":"appendix10","source":"полная 1 папка .pdf","page":9})
    for name in sample:
        references.setdefault(str(name),[]).append({"catalog":"sample_xlsx","source":TEMPLATE.name,"sheet":1})
    save(output/"catalog.json",dict(sorted(references.items())))
    print(classes["archive_output_names"],classes["all_output_names"],classes["known_region_control_names"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--well-only",action="store_true")
    p.add_argument("--sample-only",action="store_true")
    args=p.parse_args()
    cv2.setNumThreads(2)
    if args.sample_only:
        print({k:v["total"] for k,v in sample_experiment(args.output).items()})
    elif args.well_only:
        well_cases(args.output)
    else:
        main(args.output)

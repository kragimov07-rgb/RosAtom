"""Обучение по размеченным штриховкам и отдельная проверка на страницах разрезов."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from axcore.pdf import open_archive
from section_legend_model import MODEL_PATH, SOURCES, describe, kernel, mark_shapes, predict


def read_rows(name):
    with (ROOT/"validation"/name).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def field_examples(rows, sources):
    examples = []
    for source in sorted({r["source"] for r in rows}):
        info = sources[source]
        path = ROOT/info["filenames"][0]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=info["sha256"]:
                raise ValueError(f"Контрольная сумма изменилась: {path.name}")
        archive = open_archive(path)
        subset = [r for r in rows if r["source"]==source]
        for page in sorted({int(r["page"]) for r in subset}):
            image = archive.page_image(page-1,4500)
            native_width = archive.page_size(page-1)[0]
            for row in (r for r in subset if int(r["page"])==page):
                scale = image.width/int(row.get("reference_width") or native_width)
                region = tuple(round(scale*int(row[k])) for k in ("left","top","right","bottom"))
                if not (0<=region[0]<region[2]<=image.width and 0<=region[1]<region[3]<=image.height):
                    raise ValueError(f"Участок за границей рисунка: {row}")
                bgr = np.asarray(image.crop(region).convert("RGB"))[:,:,::-1].copy()
                examples.append((bgr,row))
    return examples


def variants(image):
    # Масштаб, фаза повторяющейся штриховки и контраст скана меняются от листа к листу.
    h,w = image.shape[:2]
    for box,scale,contrast in [
        ((0,0,w,h),1.,1.), ((0,0,w,h),.68,.7), ((0,0,w,h),1.6,.9),
        ((w//5,h//6,w,h),1.15,.85), ((0,0,w*4//5,h*5//6),.85,.65),
        ((w//8,0,w,h*3//4),1.4,1.), ((0,h//4,w,h),1.,.75),
    ]:
        a,b,c,d=box
        crop = image[b:max(b+1,d),a:max(a+1,c)]
        resized = cv2.resize(crop,(max(1,round(crop.shape[1]*scale)), max(1,round(crop.shape[0]*scale))),
                             interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
        yield np.uint8(255-(255-resized)*contrast)


def train(sources, train_rows, output):
    samples = []
    with np.load(ROOT/"legend/new_geology.npz",allow_pickle=False) as atlas:
        for img,name,source in zip(atlas["bgr"],atlas["names"],atlas["sources"]):
            samples.append((img,{"source":str(source),"lithology":str(name)}))
    template_count = len(samples)
    samples.extend(field_examples(train_rows,sources))
    all_marks = []
    for image,_ in samples:
        for variant in variants(image):
            marks=mark_shapes(variant)
            if len(marks):
                all_marks.append(marks[:96])
    observations=np.concatenate(all_marks)
    cv2.setRNGSeed(20261205)
    _,_,vocab=cv2.kmeans(observations,48,None,(cv2.TERM_CRITERIA_MAX_ITER+cv2.TERM_CRITERIA_EPS,60,.0001),
                         3,cv2.KMEANS_PP_CENTERS)
    data={"vocabulary":vocab,"training_region_count":np.array(len(train_rows)),
          "training_pages":np.array(sorted({r["source"]+"/"+r["page"] for r in train_rows})),
          "legend_swatch_count":np.array(template_count)}
    for key,source in SOURCES.items():
        features,labels = [],[]
        for image,row in samples:
            if row["source"]==source:
                for variant in variants(image):
                    desc=describe(variant,vocab)
                    if desc.any():
                        features.append(desc)
                        labels.append(row["lithology"])
        features=np.stack(features)
        names, ids, counts=np.unique(labels,return_inverse=True,return_counts=True)
        K=kernel(features,features).astype(np.float64)
        # Уравниваем вклад классов при разном числе подписанных участков.
        K.flat[::len(K)+1]+=.08*counts[ids]/np.median(counts)
        weights=np.linalg.solve(K,np.eye(len(names))[ids])
        data.update({key+"_examples":features,key+"_weights":weights.astype(np.float32),
                     key+"_names":names,key+"_sha":np.array(sources[source]["sha256"])})
    np.savez_compressed(output,**data)
    print(f"Обучено по {template_count} образцам из легенд и {len(samples)-template_count} участкам разрезов.")


def evaluate(sources, test_rows, weights, output):
    keys={v:k for k,v in SOURCES.items()}
    details=[]
    with np.load(weights,allow_pickle=False) as archive:
        model={k:archive[k] for k in archive.files}
    for image,row in field_examples(test_rows,sources):
        predicted=predict(image,keys[row["source"]],model)
        details.append(dict(row,predicted=predicted,correct=predicted==row["lithology"]))
    if any(d["source"]+"/"+d["page"] in set(model.get("training_pages",[])) for d in details):
        raise ValueError("Разметка проверочного листа присутствует в весах.")
    correct=sum(d["correct"] for d in details)
    def summary(records):
        return {"correct":sum(d["correct"] for d in records),"regions":len(records),
                "pages":len({(d["source"],d["page"]) for d in records})}
    groups={g:summary([r for r in details if r["cohort"]==g]) for g in sorted({r["cohort"] for r in details})}
    with weights.open("rb") as stream:
        checksum=hashlib.file_digest(stream,"sha256").hexdigest()
    per_class={name:summary([r for r in details if r["lithology"]==name])
               for name in sorted({r["lithology"] for r in details})}
    report={"test_regions":len(details),"test_pages":len({(d["source"],d["page"]) for d in details}),
            "test_names":len({d["lithology"] for d in details}),"correct":correct,"accuracy":correct/len(details),
            "classes_with_correct_prediction":sum(item["correct"]>0 for item in per_class.values()),
            "per_class":per_class,
            "cohorts":groups,"model_sha256":checksum,"training_region_count":int(model["training_region_count"]),
            "legend_swatches":int(model["legend_swatch_count"]),"training_pages":model["training_pages"].tolist(),
            "class_count_by_source":{key:len(model[key+"_names"]) for key in SOURCES},"rows":details}
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"На размеченных участках совпали {correct} из {len(details)} ({correct/len(details):.2%}).")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,default=MODEL_PATH)
    parser.add_argument("--evaluate", action="store_true",help="Проверить сохранённые веса на отложенных чертежах")
    parser.add_argument("--extra-fields", action="store_true",help="Включить независимо размеченные участки из lithology_extra_regions.csv в проверку")
    parser.add_argument("--first-pass",action="store_true",help="Воспроизвести обучение до разметки полевых участков пяти номерных архивов")
    parser.add_argument("--report",type=Path,default=ROOT/"deliverables/validation/new_legend_accuracy.json")
    args=parser.parse_args()
    if args.extra_fields and not args.evaluate:
        parser.error("--extra-fields доступен только для проверки")
    cv2.setNumThreads(2)
    sources=json.loads((ROOT/"validation/new_geology_sources.json").read_text(encoding="utf-8"))
    rows=[dict(r,cohort="folder3") for r in read_rows("folder3_regions.csv")]
    if not args.first_pass:
        rows.extend(dict(r,cohort="new_numbered_pages") for r in read_rows("numbered_regions.csv"))
    training=[r for r in rows if r["split"]=="train"]
    if args.evaluate:
        testing=[r for r in rows if r["split"]=="test"]+[dict(r,cohort="first_numbered_pages") for r in read_rows("new_geology_field_boxes.csv")]
        if args.extra_fields:
            testing.extend(dict(r,cohort="additional_field_pages") for r in read_rows("lithology_extra_regions.csv"))
        trained_pages={(r["source"],r["page"]) for r in training}
        if any((r["source"],r["page"]) in trained_pages or int(r["page"])==sources[r["source"]]["legend_page"] for r in testing):
            raise ValueError("Одна страница попала в обучение и контроль.")
        evaluate(sources,testing,args.weights,args.report)
    else:
        train(sources,training,args.weights)

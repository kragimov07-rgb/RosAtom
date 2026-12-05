"""Обучить классификатор штриховок на искажённых образцах легенд и обучающих страницах."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

# Каждый процесс обучает одну независимую легенду.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import cv2
import numpy as np

from train_legend_model import ROOT, field_examples, read_rows
from section_legend_model import MODEL_PATH as VOCABULARY_SOURCE, SOURCES, legend_swatches
from section_synthetic_model import MODEL_PATH, crop_views, feature_kernel, texture_descriptor


SEED = 12731
CATALOGS = (*SOURCES, "appendix10")


def augment(gray, rng, *, field=False):
    """Случайная внутренняя вырезка со сдвигом, у которой известна исходная порода."""
    h,w = gray.shape
    ratio = rng.uniform(.45,.99)
    cw = max(1,min(w,round(w*ratio)))
    ch = max(1,min(h,round(h*rng.uniform(.36,1.))))
    left = rng.integers(0,w-cw+1)
    top = rng.integers(0,h-ch+1)
    crop = gray[top:top+ch,left:left+cw]
    scale = rng.uniform(.85,1.15)
    if rng.random()<.30:
        scale *= rng.choice((.65,1.55))
    aspect = rng.uniform(.86,1.16)
    if field:
        # Большие поля сканирования сохраняют реальный размер штриха. Убираем
        # дальнюю часть, чтобы не передавать в один пример десятки повторов.
        crop = crop[:150,:210]
        ch,cw = crop.shape
    size = (max(2,round(cw*scale*aspect)), max(2,round(ch*scale)))
    resized = cv2.resize(crop,size,interpolation=cv2.INTER_AREA if scale<1. else cv2.INTER_CUBIC)
    angle = rng.uniform(-2.,2.)
    transform = cv2.getRotationMatrix2D(((size[0]-1)/2,(size[1]-1)/2),angle,1.)
    paper = int(np.percentile(gray,90))
    patch = cv2.warpAffine(resized,transform,size,flags=cv2.INTER_LINEAR,borderValue=paper)
    if rng.random()<.28:
        width,height = size
        x,y = int(rng.integers(width)),int(rng.integers(height))
        ink = int(rng.integers(50,185))
        if rng.random()<.7:
            p1,p2 = (((0,y),(width-1,y+int(rng.integers(-2,3)))) if rng.random()<.5
                     else ((x,0),(x+int(rng.integers(-2,3)),height-1)))
            cv2.line(patch,p1,p2,ink,1,cv2.LINE_AA)
        else:
            cv2.putText(patch,str(rng.choice(("N","3","4","5","7","10"))),(x,y),
                        cv2.FONT_HERSHEY_SIMPLEX,rng.uniform(.22,.38),ink,1,cv2.LINE_AA)
    if rng.random()<.38:
        patch = cv2.GaussianBlur(patch,(3,3),rng.uniform(.30,.78))
    contrast = rng.uniform(.61,1.17)
    noise = rng.normal(0,rng.uniform(0,2.),patch.shape).astype(np.float32)
    patch = np.clip(rng.uniform(229,255) - (paper-patch.astype(np.float32))*contrast + noise,0,255).astype(np.uint8)
    if rng.random()<.27:
        ok,compressed = cv2.imencode(".jpg",patch,(cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(52,94))))
        if not ok:
            raise RuntimeError("Не удалось воспроизвести JPEG-сжатие")
        patch = cv2.imdecode(compressed,cv2.IMREAD_GRAYSCALE)
    return patch


def feature_samples(image, rng, vocabulary, variations, *, field=False):
    gray = image if image.ndim == 2 else image.max(axis=2)
    features = []
    originals = crop_views(gray) if field else [gray]
    for view in originals:
        vector = texture_descriptor(view,vocabulary)
        if vector is not None:
            features.append(vector)
    original_count = len(features)
    for _ in range(variations):
        vector = texture_descriptor(augment(gray,rng,field=field),vocabulary)
        if vector is not None:
            features.append(vector)
    return features, len(features)-original_count


def choose_centers(samples, limit):
    if len(samples)<=limit:
        return samples
    criteria = (cv2.TERM_CRITERIA_MAX_ITER+cv2.TERM_CRITERIA_EPS,28,.0001)
    _,_,centers = cv2.kmeans(samples,limit,None,criteria,1,cv2.KMEANS_PP_CENTERS)
    return centers


def fit_catalog(job):
    key, field_data, vocabulary, variations, seed = job
    cv2.setNumThreads(1)
    index = int(key.removeprefix("appendix"))
    rng = np.random.default_rng(np.random.SeedSequence([seed,index]))
    cv2.setRNGSeed(seed+index)
    names, swatches = legend_swatches(key)
    names = np.asarray(names)
    all_features, all_weights, labels, centers = [],[],[],[]
    usable_variants, usable_field_variants = 0,0
    field_variations = 32
    for name_id,(name, image) in enumerate(zip(names,swatches,strict=True)):
        group,count = feature_samples(image,rng,vocabulary,variations)
        usable_variants += count
        if not group:
            raise ValueError(f"{key}: нечитаемый образец легенды {name}")
        synthetic = np.stack(group)
        centers.append(choose_centers(synthetic,16))
        real = []
        for field,field_name in field_data:
            if field_name==name:
                additions,count = feature_samples(field,rng,vocabulary,field_variations,field=True)
                real.extend(additions)
                usable_field_variants += count
        # На класс выделена единица веса. Если есть реальная разметка, половина
        # достаётся ей независимо от числа синтетических вариантов этого класса.
        share = .5 if real else 1.
        all_features.append(synthetic)
        all_weights.extend([share/len(synthetic)]*len(synthetic))
        labels.extend([name_id]*len(synthetic))
        if real:
            field_vectors = np.stack(real)
            centers.append(choose_centers(field_vectors,min(12,max(3,len(real)//6))))
            all_features.append(field_vectors)
            all_weights.extend([.5/len(real)]*len(real))
            labels.extend([name_id]*len(real))
    centers = np.concatenate(centers)
    x = np.concatenate(all_features)
    phi = feature_kernel(x,centers).astype(np.float64)
    wphi = phi.T*np.asarray(all_weights)
    gram = wphi@phi
    gram.flat[::len(gram)+1] += .003
    target = np.eye(len(names))[labels]
    weights = np.linalg.solve(gram,wphi@target)
    summary = {"swatches":len(names),"synthetic_generated":len(names)*variations,
               "synthetic_with_ink":usable_variants,"field_regions":len(field_data),
               "field_variants_generated":len(field_data)*field_variations,
               "field_variants_with_ink":usable_field_variants,"training_vectors":len(x)}
    arrays = {key+"_centers":centers, key+"_weights":weights.astype(np.float32), key+"_names":names}
    print(key,summary,flush=True)
    return key, arrays, summary


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def train(output,report,variations,workers,seed):
    if output.resolve()==VOCABULARY_SOURCE.resolve():
        raise ValueError("Для новой модели укажите отдельный выходной файл")
    sources = json.loads((ROOT/"validation/new_geology_sources.json").read_text(encoding="utf-8"))
    rows = [r for f in ("folder3_regions.csv","numbered_regions.csv") for r in read_rows(f) if r["split"]=="train"]
    pages = sorted({r["source"]+"/"+r["page"] for r in rows})
    for row in rows:
        if int(row["page"])==sources[row["source"]]["legend_page"]:
            raise ValueError("Страница легенды ошибочно обозначена как полевая разметка")
    with np.load(VOCABULARY_SOURCE,allow_pickle=False) as base:
        if set(base["training_pages"].tolist()) != set(pages):
            raise ValueError("Обучающие страницы словаря форм отличаются от заданной выборки")
        vocabulary = base["vocabulary"]
    fields = field_examples(rows,sources)
    jobs = [(key,[(img,r["lithology"]) for img,r in fields if r["source"]==SOURCES.get(key)],
             vocabulary,variations,seed) for key in CATALOGS]
    data = {"training_pages":np.asarray(pages),"training_region_count":np.array(len(rows)),
            "augmentation_count":np.array(variations),"seed":np.array(seed),"vocabulary":vocabulary}
    catalogs = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, arrays, summary in pool.map(fit_catalog,jobs):
            data.update(arrays)
            catalogs[key] = summary
    data["legend_swatch_count"] = np.array(sum(catalogs[key]["swatches"] for key in SOURCES))
    data["appendix10_swatch_count"] = np.array(catalogs["appendix10"]["swatches"])
    output.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=output.parent,suffix=".npz",delete=False) as temp:
        staging = Path(temp.name)
    try:
        np.savez_compressed(staging,**data)
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)
    paths = [VOCABULARY_SOURCE,ROOT/"legend/new_geology.npz",ROOT/"legend/appendix10.png",
             ROOT/"legend/appendix10.txt",ROOT/"validation/folder3_regions.csv",ROOT/"validation/numbered_regions.csv",
             ROOT/"validation/new_geology_sources.json",ROOT/"section_synthetic_model.py",Path(__file__)]
    record = {"seed":seed,"variants_per_swatch":variations,"catalogs":catalogs,"training_pages":pages,
              "field_region_count":len(rows),"weights_sha256":sha256(output),
              "input_sha256":{p.resolve().relative_to(ROOT).as_posix():sha256(p) for p in paths},
              "input_pdfs_sha256":{k:v["sha256"] for k,v in sources.items()}}
    report.parent.mkdir(exist_ok=True,parents=True)
    report.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,default=MODEL_PATH)
    parser.add_argument("--report",type=Path,default=ROOT/"work/synthetic_rocks/train.json")
    parser.add_argument("--variants",type=int,default=300)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--seed",type=int,default=SEED)
    args = parser.parse_args()
    if args.variants < 1 or args.workers < 1:
        parser.error("Число вариантов и процессов должно быть положительным")
    train(args.weights,args.report,args.variants,args.workers,args.seed)

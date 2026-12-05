"""Сравнить чтение около оси на фиксированных листах и первых подошвах 17905."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from axcore.pdf import open_archive
from section_legend_model import SOURCES, model, predict, describe, kernel
from train_legend_model import read_rows


def original(image, x, top, bottom, key):
    a = max(0,round(top+min((bottom-top)*.20,4)))
    b = min(image.shape[0],max(a+1,round(bottom-min((bottom-top)*.20,4))))
    l,r = (max(0,x-190),max(0,x-4)) if x>=40 else (x+4,min(image.shape[1],x+190))
    img=image[a:b,l:r]
    return predict(img,key) if img.size else None


def line_slope(image, x, y, reach):
    """Направление протяжённого штриха непосредственно у пересечения со стволом."""
    dx=np.arange(-reach,reach+1,2)
    dx=dx[(np.abs(dx)>5) & (x+dx>=0) & (x+dx<image.shape[1])]
    if len(dx)<12:
        return 0.
    slopes = np.linspace(-.30,.30,25)
    offsets = np.arange(-3,4)
    rows = np.rint(y+offsets[:,None,None]+slopes[:,None]*dx).astype(int)
    low,high = rows.min()-3,rows.max()+4
    gray = image[max(0,low):min(image.shape[0],high),x+dx].max(axis=2).astype(np.int16)
    if len(gray)<2:
        return 0.
    def at(delta):
        return gray[np.clip(rows-max(0,low)+delta,0,len(gray)-1),np.arange(len(dx))]
    contrast = np.minimum(at(-3),at(3))-at(0)
    evidence = (contrast>14).mean(axis=-1)
    # Близость к заданной подошве и слабый наклон предпочтительны при равной поддержке.
    score = evidence-.008*np.abs(offsets[:,None])-.06*np.abs(slopes)
    dy, which = np.unravel_index(score.argmax(),score.shape)
    return float(slopes[which]) if evidence[dy,which] >= .42 else 0.


def multi(image, x, top, bottom, key):
    reach=max(44,min(265,round(image.shape[1]*.047)))
    thick=bottom-top
    slope_a, slope_b = (line_slope(image,x,y,reach) for y in (top,bottom))
    margin=min(4.,.20*thick)
    nrows=max(1,round(min(320.,thick-2*margin)))
    data=model()
    features=[]
    # Если геометрия тонкого прослоя не читается, дальние фрагменты ненадёжны.
    outer = reach if thick>reach*.14 or slope_a or slope_b else max(30,reach//2)
    for sign in (-1,1):
        for offsets in np.array_split(np.arange(5,outer+1),2):
            xs=(x+sign*offsets)
            xs=xs[(xs>=0)&(xs<image.shape[1])]
            if len(xs)<8:
                continue
            start=top+margin+slope_a*(xs-x)
            end=bottom-margin+slope_b*(xs-x)
            good=(end>=start)&(start>=0)&(end<image.shape[0])
            if good.sum()<8:
                continue
            xs,start,end=xs[good],start[good],end[good]
            rows=np.rint(np.linspace(start,end,nrows)).astype(int)
            patch=image[rows,xs]
            if sign<0:
                patch=patch[:,::-1]
            # Удаляем локальные цветные чернила; фоновая заливка не является знаком породы.
            if min(patch.shape[:2])>=3:
                med=cv2.medianBlur(patch,5)
                diff=patch.astype(np.int16)-med
                contaminated=np.ptp(diff,axis=2)>35
                patch=np.where(contaminated[:,:,None],med,patch)
            descriptor=describe(patch,data["vocabulary"])
            if descriptor.any():
                features.append(descriptor)
    if not features:
        return None
    score = kernel(np.stack(features),data[key+"_examples"]) @ data[key+"_weights"]
    return str(data[key+"_names"][np.argmax(score.mean(axis=0))])


def evaluate_field(split):
    rows=[r for name in ("folder3_regions.csv","numbered_regions.csv") for r in read_rows(name) if r["split"]==split]
    if split=="test":
        rows.extend(read_rows("new_geology_field_boxes.csv"))
    manifest=json.loads((ROOT/"validation/new_geology_sources.json").read_text(encoding="utf-8"))
    results=[]
    for key,source in SOURCES.items():
        archive=open_archive(ROOT/manifest[source]["filenames"][0])
        selected=[r for r in rows if r["source"]==source]
        for page in sorted({int(r["page"]) for r in selected}):
            native_width=archive.page_size(page-1)[0]
            image=np.asarray(archive.page_image(page-1,4500))[:,:,::-1]
            for row in (r for r in selected if int(r["page"])==page):
                factor=image.shape[1]/int(row.get("reference_width") or native_width)
                l,t,r,b=[round(int(row[c])*factor) for c in ("left","top","right","bottom")]
                x=(l+r)//2
                d=dict(row,x_px=x,top_px=t,bottom_px=b,oracle=predict(image[t:b,l:r],key))
                for label,method in [("single",original),("multi",multi)]:
                    start=time.perf_counter()
                    d[label]=method(image,x,t,b,key)
                    d[label+"_seconds"]=round(time.perf_counter()-start,5)
                results.append(d)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("train","test"))
    p.add_argument("output",type=Path)
    args=p.parse_args()
    cv2.setNumThreads(2)
    rows=evaluate_field(args.split)
    scores={name:sum(r["lithology"]==r[name] for r in rows) for name in ("oracle","single","multi")}
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(dict(rows=rows,correct=scores,total=len(rows)),ensure_ascii=False,indent=2),encoding="utf-8")
    print(scores,len(rows))

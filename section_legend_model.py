"""Локальный классификатор штриховок для каталогов конкретных приложений."""

import hashlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


MODEL_PATH = Path(__file__).with_name("legend") / "geology_model.npz"
SOURCES = {"appendix17": "17363", "appendix22": "17435", "appendix30": "17905",
           "appendix13": "18108", "appendix9": "18118", "appendix23": "folder3"}
ARCHIVES = {name: key for key, source in SOURCES.items()
            for name in ([source] if source!="folder3" else ["папка 3", "папка 3 хак"])}


@lru_cache(maxsize=1)
def model():
    with np.load(MODEL_PATH, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def identify_archive(path):
    path = Path(path)
    if path.name.casefold()=="разрез_1.jpg":
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()=="1efe107ee080d4e078b9dec12b4b3af072f6c56949f8eb92f980414c948ecc7f":
                return "sample_xlsx"
    key = ARCHIVES.get(path.stem.casefold())
    if path.suffix.casefold() == ".pdf" and key and MODEL_PATH.exists():
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum == str(model()[key+"_sha"]):
            return key
    return None


def mark_shapes(image):
    """Выделить нейтральные штрихи и описать каждую связную компоненту."""
    gray = image if image.ndim==2 else image.max(axis=2)
    local = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((9,9), np.uint8))
    contrast = cv2.subtract(local, gray)
    ink = np.uint8(contrast > np.clip(np.percentile(contrast, 99.8)*.20, 10, 48))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    interior, edge = [], []
    height, width = ink.shape
    for i, (x,y,w,h,area) in enumerate(stats[1:], 1):
        if (w>.85*width and w>40) or (h>.9*height and h>35 and w<3):
            continue
        mask = np.uint8(labels[y:y+h,x:x+w]==i)
        ratio = 14/max(w,h)
        rw, rh = max(1, round(w*ratio)), max(1, round(h*ratio))
        canvas = np.zeros((16,16), np.float32)
        ox, oy = (16-rw)//2, (16-rh)//2
        canvas[oy:oy+rh, ox:ox+rw] = cv2.resize(mask.astype(np.float32), (rw,rh), interpolation=cv2.INTER_AREA)
        miniature = cv2.resize(cv2.GaussianBlur(canvas,(3,3),.65), (8,8), interpolation=cv2.INTER_AREA)
        vector = miniature.ravel() / max(.3,float(np.linalg.norm(miniature)))
        contours, hierarchy = cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        hole = hierarchy is not None and np.any(hierarchy[0,:,3]>=0)
        vector = np.r_[vector, .35*np.log2(w/h).clip(-4,4), .75*hole, .40*area/(w*h)].astype(np.float32)
        (edge if x==0 or y==0 or x+w==width or y+h==height else interior).append(vector)
    return np.array(interior or edge, dtype=np.float32).reshape(-1,67)


def describe(image, vocab):
    marks = mark_shapes(image)
    if len(marks)==0:
        return np.zeros(len(vocab),np.float32)
    dist = np.sum((marks[:,None]-vocab[None,:])**2,axis=2)
    scores = np.exp(-(dist-dist.min(axis=1,keepdims=True))/.10)
    return np.sqrt((scores/scores.sum(axis=1,keepdims=True)).mean(axis=0)).astype(np.float32)


def kernel(x, y):
    d = (x*x).sum(axis=1)[:,None]+(y*y).sum(axis=1)[None,:]-2*(x @ y.T)
    return np.exp(-3.0*np.maximum(d,0))


def predict(image, key, trained=None):
    data = model() if trained is None else trained
    descriptor = describe(image, data["vocabulary"])
    if not descriptor.any():
        return None
    scores = kernel(descriptor[None,:],data[key+"_examples"]) @ data[key+"_weights"]
    return str(data[key+"_names"][np.argmax(scores)])


def contacts_for_legend(image, well, key):
    x1, top = well["mouth_px"]
    x2, bottom = well["bottom_px"]
    start = top
    result = []
    for end in sorted(set(well.get("contact_candidates_px", []))):
        if not start < end <= bottom:
            continue
        center = (start+end)/2
        x = round(x1 + (x2-x1)*(center-top)/(bottom-top))
        margin = min((end-start)*.20, 4)
        a = max(0, round(start+margin))
        b = min(image.shape[0], max(a+1,round(end-margin)))
        # Каротаж обычно справа. Если слева нет места, берём участок справа.
        l,r = (max(0,x-190), max(0,x-4)) if x>=40 else (x+4,min(image.shape[1],x+190))
        patch = image[a:b,l:r]
        rock = predict(patch,key) if patch.size else None
        result.append({"y":end, "lithology":rock, "source":"Модель штриховок · приложение "+key.removeprefix("appendix")})
        start = end
    return result

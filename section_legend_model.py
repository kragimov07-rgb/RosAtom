"""Локальный классификатор штриховок для каталогов конкретных приложений."""

import hashlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from axcore.pdf import open_archive


MODEL_PATH = Path(__file__).with_name("legend") / "geology_model.npz"
SOURCES = {"appendix17": "17363", "appendix22": "17435", "appendix30": "17905",
           "appendix13": "18108", "appendix9": "18118", "appendix23": "folder3"}
LAYOUT_PATH = MODEL_PATH.with_name("legend_layouts.npz")


@lru_cache(maxsize=1)
def model():
    with np.load(MODEL_PATH, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


@lru_cache(maxsize=7)
def legend_swatches(key):
    """Названия и образцы BGR в исходном порядке строк выбранной легенды."""
    if key == "appendix10":
        path = MODEL_PATH.with_name("appendix10.txt")
        names = path.read_text(encoding="utf-8").splitlines()
        atlas = cv2.imdecode(np.frombuffer(path.with_suffix(".png").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        return names, np.stack(np.vsplit(atlas, len(names)))
    with np.load(MODEL_PATH.with_name("new_geology.npz"), allow_pickle=False) as atlas:
        selected = atlas["sources"] == SOURCES[key]
        return atlas["names"][selected].tolist(), atlas["bgr"][selected]


def legend_layout(page):
    """Миниатюра основной части листа с образцами и расшифровками без рамки и штампа."""
    w, h = page.size
    content = page.crop((round(.035*w),round(.045*h),round(.94*w),round(.79*h)))
    gray = np.asarray(content.convert("L").resize((192,128), Image.Resampling.BOX))
    return 255-gray


@lru_cache(maxsize=1)
def legend_layouts():
    with np.load(LAYOUT_PATH, allow_pickle=False) as data:
        return {key:data[key] for key in data.files}


def match_layout(page, references):
    current = legend_layout(page).astype(np.float32).ravel()
    current -= current.mean()
    norm = np.linalg.norm(current)
    if norm < 1:
        return None
    scores = []
    for key, layout in references.items():
        target = layout.astype(np.float32).ravel()
        target -= target.mean()
        scores.append((float(current @ target / (norm * max(1.,np.linalg.norm(target)))), key))
    scores.sort(reverse=True)
    if scores and scores[0][0] >= .975 and (len(scores)==1 or scores[0][0]-scores[1][0] >= .035):
        return scores[0][1]
    return None


def identify_archive(path, archive=None):
    path = Path(path)
    if path.suffix.casefold() in (".jpg", ".jpeg"):
        # На оригинальном листе прямо указано приложение 23. Переименование JPG
        # сохраняет выбор легенды, другой файл с тем же именем его не наследует.
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()=="1efe107ee080d4e078b9dec12b4b3af072f6c56949f8eb92f980414c948ecc7f":
                return "appendix23"
    if path.suffix.casefold() != ".pdf" or not LAYOUT_PATH.is_file():
        return None
    archive = open_archive(path) if archive is None else archive
    matches = set()
    # В проверенных комплектах легенда находится на первом, втором или девятом листе.
    # Несколько разных легенд в одном комплекте требуют выбора для конкретного разреза.
    for index in (0, 1, 8):
        if index < len(archive):
            try:
                page = archive.page_image(index, 1000)
            except (KeyError, AttributeError, OSError):
                continue
            key = match_layout(page,legend_layouts())
            if key:
                matches.add(key)
    return matches.pop() if len(matches)==1 else None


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
    return predict_patches([image], key, trained)


def patch_class_scores(patches, key, trained=None):
    data = model() if trained is None else trained
    descriptors = [describe(patch, data["vocabulary"]) for patch in patches if patch.size]
    valid = [item for item in descriptors if item.any()]
    if not valid:
        return data[key+"_names"], None
    scores = kernel(np.stack(valid),data[key+"_examples"]) @ data[key+"_weights"]
    return data[key+"_names"], scores.mean(axis=0)


def predict_patches(patches, key, trained=None):
    names, scores = patch_class_scores(patches, key, trained)
    return str(names[np.argmax(scores)]) if scores is not None else None


def layer_patch_box(image, well, start, end):
    x1, top = well["mouth_px"]
    x2, bottom = well["bottom_px"]
    center = (start+end)/2
    x = round(x1 + (x2-x1)*(center-top)/(bottom-top))
    margin = min((end-start)*.20, 4)
    a = max(0, round(start+margin))
    b = min(image.shape[0], max(a+1,round(end-margin)))
    # Каротаж обычно справа. Если слева нет места, берём участок справа.
    l,r = (max(0,x-190), max(0,x-4)) if x>=40 else (x+4,min(image.shape[1],x+190))
    return l,a,r,b


def layer_patch(image, well, start, end):
    l,a,r,b = layer_patch_box(image,well,start,end)
    return image[a:b,l:r]


def contacts_for_legend(image, well, key):
    from section_tectonics import clean_tectonic_patch
    top, bottom = well["mouth_px"][1], well["bottom_px"][1]
    start = top
    result = []
    for end in sorted(set(well.get("contact_candidates_px", []))):
        if not start < end <= bottom:
            continue
        l,a,r,b = layer_patch_box(image,well,start,end)
        margin = min((end-start)*.20, 4)
        # У тонкого слоя сдвиг на ширину штриха может обрезать знак штриховки.
        # Три окна используют запас до границ слоя и усредняют оценки пород.
        shift = min(2, round(margin), a, image.shape[0]-b) if b-a < 32 else 0
        offsets = (-shift, 0, shift) if shift else (0,)
        patches = [clean_tectonic_patch(image[a+i:b+i,l:r], (l,a+i,r,b+i), well.get("overlays",()))
                   for i in offsets]
        rock = predict_patches(patches, key)
        result.append({"y":end, "lithology":rock, "source":"Модель штриховок · приложение "+key.removeprefix("appendix")})
        start = end
    return result

"""Выбор рабочей легенды по видимой штриховке, если в PDF отсутствует известный лист обозначений."""

import math
import json
import re
import sqlite3
from contextlib import closing
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np
import cv2

from section_synthetic_model import feature_kernel, synthetic_model, texture_descriptor

CATALOG = Path(__file__).with_name("legend") / "catalog.sqlite3"


@lru_cache(maxsize=1)
def catalog_index():
    """Образцы сгруппированы по печатному каталогу. Дескрипторы взяты непосредственно из его PNG."""
    with closing(sqlite3.connect(CATALOG.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT l.id, s.lithology, s.texture_f32le
            FROM legends l JOIN swatches s ON s.legend_id=l.id
            ORDER BY l.appendix, s.ordinal
        """).fetchall()
    result = {}
    for key, name, vector in rows:
        if vector is not None:
            result.setdefault(key, []).append((name, np.frombuffer(vector, dtype="<f4")))
    return {key: (tuple(name for name, _ in rows), np.stack([v for _, v in rows]))
            for key, rows in result.items()}


def _spread(items, limit):
    if len(items) <= limit:
        return items
    return [items[i] for i in np.linspace(0, len(items) - 1, limit, dtype=int)]


def _parse_legend_reference(text):
    """Доступный OCR читает кириллицу похожими латинскими знаками."""
    m = re.fullmatch(r"(.+?)\s*[сc][мm][.,:]?\s*([^\s\d]{2,15}?)\s*[.,:]?\s*(\d{1,2})[.)]?\s*",
                     text.casefold().strip())
    if not m:
        return None
    phrase, abbreviation = (re.sub(r"[^\w]", "", part) for part in m.groups()[:2])
    headings = ("условныеобозначения", "ycjiobhbie0603hayehh9")
    appendix = ("прил", "приложение", "приложении", "iphji", "ipwi", "phi")
    if (max(SequenceMatcher(None, phrase, v).ratio() for v in headings) >= .62
            and max(SequenceMatcher(None, abbreviation, v).ratio() for v in appendix) >= .55):
        return "appendix" + str(int(m[3]))
    return None


def _footer_lines(image):
    """Соединить текст строки у нижнего поля скана, отбросив рамки и сетки таблиц."""
    height, width = image.shape[:2]
    top = round(.75 * height)
    gray = image[top:] if image.ndim == 2 else image[top:].max(axis=2)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray < 175))
    widths, heights = stats[:, 2], stats[:, 3]
    keep = (widths >= 2) & (widths <= .012*width) & (heights >= 3) & (heights <= .015*width)
    keep[0] = False
    kernel = np.ones((3, max(7, round(width*.005))), np.uint8)
    words = cv2.morphologyEx(keep[labels].astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    _, _, stats, _ = cv2.connectedComponentsWithStats(words)
    groups = sorted(((int(x), int(y), int(w), int(h)) for x,y,w,h,_ in stats[1:]
                     if 3 <= h < .018*width and w > 2*h), key=lambda box: box[0])
    used = set()
    lines = []
    for i, (x, y, w, h) in enumerate(groups):
        if i in used:
            continue
        right, bottom = x+w, y+h
        for j in range(i+1, len(groups)):
            nx, ny, nw, nh = groups[j]
            if nx > right + 2.2*h:
                break
            if nx < right or min(bottom, ny+nh)-max(y, ny) < .6*min(h, nh):
                continue
            right, y, bottom = nx+nw, min(y, ny), max(bottom, ny+nh)
            used.add(j)
        if .035*width < right-x < .44*width and 6 < (right-x)/(bottom-y) < 52:
            pad = max(2, round(.2*(bottom-y)))
            box = [max(0,x-pad), max(top,y+top-pad), min(width,right+pad), min(height,bottom+top+pad)]
            lines.append(box)
    return sorted(lines, key=lambda b: -b[1])[:40]


def _read_references(image, engine, index):
    if not callable(getattr(engine, "text_recognizer", None)):
        return []
    boxes = _footer_lines(image)
    if not boxes:
        return []
    def tile(box, height):
        l, t, r, b = box
        crop = image[t:b, l:r]
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        return cv2.resize(crop, (max(1, round((r-l)*height/(b-t))), height), interpolation=cv2.INTER_CUBIC)
    found = []
    for start in range(0, len(boxes), 8):
        batch = boxes[start:start+8]
        reads, _ = engine.text_recognizer([tile(box, 35) for box in batch])
        if reads is None:
            continue
        for box, (text, confidence) in zip(batch, reads):
            key = _parse_legend_reference(text)
            if key not in index or confidence < .62:
                continue
            repeat, _ = engine.text_recognizer([tile(box, 44)])
            if repeat and _parse_legend_reference(repeat[0][0]) == key and repeat[0][1] >= .62:
                found.append({"legend": key, "text": text, "box_px": box})
    return found


def _sample_boxes(image, profiles, *, include_interval=False):
    height, width = image.shape[:2]
    shafts = []
    for profile in profiles:
        bounds = profile.get("bounds_px") or (0, 0, width, height)
        if not _finite_sequence(bounds, 4):
            continue
        x1, y1, x2, y2 = bounds
        bounds = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        wells = [w for w in profile.get("wells") or ()
                 if isinstance(w, dict) and _finite_sequence(w.get("mouth_px"), 2)
                 and _finite_sequence(w.get("bottom_px"), 2) and w["bottom_px"][1] > w["mouth_px"][1]]
        wells.sort(key=lambda w: w["mouth_px"][0])
        shafts.extend((bounds, well, wells) for well in wells)
    for index, (bounds, well, neighbors) in enumerate(_spread(shafts, 10)):
        left, top, right, bottom = bounds
        mx, my = well["mouth_px"]
        bx, by = well["bottom_px"]
        upper, lower = max(top, my), min(bottom, by)
        if lower - upper < 12:
            continue
        # Кандидаты принадлежат детектору линий и не требуют знания каталога.
        cuts = [upper, *sorted({y for y in well.get("contact_candidates_px") or () if _finite(y) and upper < y < lower}), lower]
        intervals = []
        for boundary, (a, b) in enumerate(zip(cuts, cuts[1:])):
            if b - a < 12:
                continue
            # На длинном однородном интервале сохраняем несколько разнесённых
            # фрагментов, даже если исходный детектор не нашёл ни одной границы.
            parts = max(1, min(6, int(np.ceil((b - a) / 110))))
            edges = np.linspace(a, b, parts + 1)
            intervals.extend((boundary, start, end) for start, end in zip(edges[:-1], edges[1:]))
        for boundary, a, b in _spread(intervals, 8):
            cy = (a + b) / 2
            cx = round(mx + (bx - mx) * (cy - my) / (by - my))
            y0, y9 = round(max(a + 2, cy - 40)), round(min(b - 2, cy + 40))
            # Избегаем осей соседних скважин и каротажной кривой справа.
            axes = [round(x + (w["bottom_px"][0] - x) * (cy-y) / (w["bottom_px"][1]-y))
                    for w in neighbors if w is not well for x, y in (w["mouth_px"],)
                    if y <= cy < w["bottom_px"][1]]
            l = max(left, cx - 165, max((x + 25 for x in axes if x < cx), default=left))
            r = min(right, cx + 180, min((x - 12 for x in axes if x > cx), default=right))
            x0, x9 = (l, cx - 10) if cx - 10 - l >= 55 else (cx + 25, r)
            x0, x9 = max(left, x0), min(right, x9)
            if x9 - x0 >= 36 and y9 - y0 >= 8:
                box = (int(x0), int(y0), int(x9), int(y9))
                yield (index, boundary, box) if include_interval else (index, box)


def _finite(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and math.isfinite(value)


def _finite_sequence(value, length):
    return isinstance(value, (list, tuple)) and len(value) == length and all(_finite(v) for v in value)


@lru_cache(maxsize=1)
def _palettes():
    with closing(sqlite3.connect(CATALOG.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT legend_id,png FROM symbols WHERE kind='geochemistry' ORDER BY legend_id,ordinal")
        colors = {}
        for key, blob in rows:
            rgb = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)[0, 0, ::-1]
            colors.setdefault(key, []).append(rgb)
    original = json.loads((CATALOG.parent / "geochemical_colors.json").read_text(encoding="utf-8"))
    excluded = {k: np.float32([s["rgb"] for s in v["exclusions"]]) for k,v in original.items()}
    return {k: np.float32(v) for k,v in colors.items()}, excluded


def _field_color(patch):
    """Measure a broad connected pale fill, away from ore, water and pencil lines."""
    if patch.ndim != 3 or patch.shape[2] != 3:
        return None
    rgb = patch[::2, ::2, ::-1]
    keep = (rgb.min(axis=2) > 155) & (np.ptp(rgb, axis=2) >= 8)
    mask = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return None
    best = 1 + np.argmax(stats[1:, 4])
    if stats[best, 4] < max(12, .15 * mask.size):
        return None
    pixels = rgb[labels == best].astype(np.float32)
    median = np.median(pixels, axis=0)
    if np.mean(np.linalg.norm(pixels - median, axis=1) < 7) < .6:
        return None
    return median


def _palette_decision(groups, scores):
    palettes, exclusions = _palettes()
    fields = np.float32([np.median(colors, axis=0) for colors in groups.values()])
    if len(fields) == 0:
        return {"interval_count": 0, "used": False}
    ranked = []
    for key, palette in palettes.items():
        dist = np.linalg.norm(fields[:,None] - palette, axis=2).min(axis=1)
        nuisance = np.linalg.norm(fields[:,None] - exclusions[key], axis=2).min(axis=1)
        # If coloured ore or organic inclusions explain a patch just as well, it cannot vote.
        eligible = dist + 1 < nuisance
        value = float(np.mean(np.exp(-.5 * (dist/5)**2) * eligible))
        ranked.append({"legend": key, "score": round(value, 5), "support": int(np.sum((dist <= 7) & eligible))})
    ranked.sort(key=lambda r: (-r["score"], r["legend"]))
    best = ranked[0]
    info = {"interval_count": len(fields), "used": False, "scores": ranked}
    if best["support"] < 2 or best["score"] < .24 or best["score"] - ranked[1]["score"] < .12:
        return info
    # Combine two kinds of evidence only if the physical hatches are ambiguous.
    # A distinctive recurring colour can resolve the tie; retain the hatch leader otherwise.
    if scores[0]["score"] - scores[1]["score"] > .05:
        return info
    by_id = {r["legend"]: r["score"] for r in ranked}
    combined = sorted([dict(r, hatch_score=r["score"],
                            score=round(.8*r["score"] + .2*by_id[r["legend"]],5)) for r in scores],
                      key=lambda r: -r["score"])
    if combined[0]["legend"] == best["legend"]:
        scores[:] = combined
        info["used"] = True
    return info


def _ink_patch(image):
    gray = image if image.ndim == 2 else image.max(axis=2)
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
    mask = np.uint8(ink > max(13, .15 * np.percentile(ink, 99.5)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = (stats[:, 2] < .85 * gray.shape[1]) & (stats[:, 3] < .95 * gray.shape[0])
    keep[0] = False
    ink[~keep[labels]] = 0
    return cv2.GaussianBlur(ink, (3, 3), .7)


@lru_cache(maxsize=7)
def _scaled_swatches(key):
    with closing(sqlite3.connect(CATALOG.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT png FROM swatches WHERE legend_id=? AND texture_f32le IS NOT NULL "
                          "ORDER BY ordinal", (key,))
        masks = [_ink_patch(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)) for (png,) in rows]
    # При подготовке атласа прямоугольные поля переходили к сетке 96 x 48.
    # Допускаем различие геометрии по осям и разные масштабы двух сканов.
    return [[cv2.resize(mask, None, fx=1.1*s, fy=s,
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) for mask in masks]
            for s in (.65, .85, 1.05, 1.25, 1.45, 1.65)]


def _ruling_match(patch, swatch):
    h, w = patch.shape
    sh, sw = swatch.shape
    th, tw = min(sh, h), min(sw, w)
    left = (sw - tw) // 2
    # Если слой тоньше шаблона, на рисунке видна только часть периода.
    starts = (0, (sh-th)//2, sh-th) if sh > 1.25*h else ((sh-th)//2,)
    best = 0.
    for top in starts:
        region = swatch[top:top+th, left:left+tw]
        if region.std() >= 4:
            values = cv2.matchTemplate(patch, region, cv2.TM_CCOEFF_NORMED)
            best = max(best, float(cv2.minMaxLoc(values)[1]))
    return best


def _texture_evidence(patches, vectors, weights, index, use_rulings):
    samples = np.stack(vectors)
    evidence = []
    for key, (_, descriptors) in index.items():
        similarity = feature_kernel(samples, descriptors)
        printed = similarity.max(axis=1)
        if not use_rulings:
            evidence.append(printed)
            continue
        # Форма штриха отбирает четыре породы. Совпадение повторяющегося узора
        # проверяется со сдвигом фазы и единым относительным масштабом для листа.
        nearest = np.argsort(similarity, axis=1)[:, -4:]
        scales = [[max(_ruling_match(patch, scaled[i]) for i in candidates)
                   for patch, candidates in zip(patches, nearest)] for scaled in _scaled_swatches(key)]
        scales = np.asarray(scales)
        chosen = np.argmax(scales @ weights)
        evidence.append(.8 * scales[chosen] + .2 * printed)
    return np.stack(evidence, axis=1)


def select_fallback_legend(image, profiles, engine=None):
    """Ранжировать объединённый каталог; оценка сравнительная и не является вероятностью."""
    index = catalog_index()
    model = synthetic_model()
    references = _read_references(image, engine, index)
    keys = {ref["legend"] for ref in references}
    vectors, wells, patches = [], [], []
    color_groups = {}
    for well, boundary, (l, t, r, b) in _sample_boxes(image, profiles, include_interval=True):
        patch = image[t:b, l:r]
        if len(keys) != 1:
            color = _field_color(patch)
            if color is not None:
                color_groups.setdefault((well,boundary), []).append(color)
        vector = texture_descriptor(patch, model["vocabulary"])
        if vector is not None:
            vectors.append(vector)
            wells.append(well)
            if len(keys) != 1:
                patches.append(_ink_patch(patch))

    scores = []
    if vectors:
        # Разные объёмы скважин не дают одной длинной скважине перевес над листом.
        counts = np.bincount(wells)
        weights = 1. / (counts[wells] * len(set(wells)))
        evidence = _texture_evidence(patches, vectors, weights, index, use_rulings=len(keys) != 1)
        averages = weights @ evidence
        for i, key in enumerate(index):
            support = int(np.sum((evidence[:, i] == evidence.max(axis=1)) &
                                 (evidence[:, i] - np.max(np.delete(evidence, i, axis=1), axis=1) > .015)))
            scores.append({"legend": key, "score": round(float(averages[i]), 5), "support": support})
    else:
        scores = [{"legend": key, "score": 0.0, "support": 0} for key in index]
    # При точном равенстве выбираем наиболее широкий набор расшифровок.
    scores.sort(key=lambda s: (-s["score"], -len(index[s["legend"]][0]), s["legend"]))
    best = scores[0]
    margin = round(best["score"] - scores[1]["score"], 5)
    confidence = "low"
    if len(wells) >= 4 and len(set(wells)) >= 2 and best["support"] >= 2 and margin >= .025:
        confidence = "medium"
    if best["support"] >= 5 and len(set(wells)) >= 3 and margin >= .065:
        confidence = "high"
    color_info = None
    if len(keys) != 1 and vectors:
        color_info = _palette_decision(color_groups, scores)
        if color_info["used"]:
            color_info.update(hatch_legend=best["legend"], hatch_margin=margin)
            if best["legend"] != scores[0]["legend"]:
                confidence = "low"
            best = scores[0]
            margin = round(best["score"] - scores[1]["score"], 5)
    result = {"legend": best["legend"], "method": "hatch_catalog", "confidence": confidence,
              "basis": "hatches" if vectors else "default", "sample_count": len(vectors),
              "well_count": len(set(wells)), "margin": margin, "scores": scores}
    if references:
        result["printed_references"] = references
    if color_info is not None:
        result["color_evidence"] = color_info
    if len(keys) == 1:
        result.update(legend=references[0]["legend"], basis="printed_legend_reference", confidence="high")
    return result

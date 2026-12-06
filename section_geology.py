"""Подсказки по образцам приложения 10, стр. 9 первой части архива."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from section_intervals import confirmed_label_grade, interval_labels, reconcile_intervals, strict_contour_matches
from section_ore_revision import CONTOUR_LEGENDS, CONTOUR_REVISION, replace_automatic_ore
from section_ore_contours import color_crossings, measured_crossing, ore_contours
from section_legend_model import SOURCES, contacts_for_legend, layer_patch_box, legend_swatches, predict
from section_hatch_match import HatchMatch, build_templates, match_symbols
from section_hatch_overlap import overlap_match, overlap_scores
from section_calibration import vertical_scale
from section_beds import bottom_ornaments, crowded_ornament, interval_ornament, nearby_hatch_axes, traced_floors
from section_color_contacts import confirmed_color_floors
from section_overlays import overlays_for_well
from section_tectonics import clean_tectonic_patch, detect_tectonics


LEGEND = Path(__file__).with_name("legend") / "appendix10.txt"
SAMPLE_CATALOG = LEGEND.with_name("sample_xlsx.npz")
LEGENDS = {"appendix10": "Приложение 10"}
LEGENDS.update({key:"Приложение "+key.removeprefix("appendix")+" · обученная модель" for key in SOURCES})
ROCK_METHODS = {"auto": "Автовыбор по легенде", "model": "Штатный классификатор", "synthetic": "Текстуры из легенды",
                "symbols": "Сопоставление отдельных знаков",
                "overlap": "Совпадение чёрных пикселей"}


def current_legend(key):
    return "appendix23" if key == "sample_xlsx" else key


def resolve_rock_method(legend, method):
    return "synthetic" if method == "auto" else method


@lru_cache(maxsize=7)
def symbol_templates(key):
    names, images = legend_swatches(key)
    return build_templates(images, names)


def match_hatch(patch, key, method):
    if method == "synthetic":
        from section_synthetic_model import checked_texture_scores
        scores, signs, original = checked_texture_scores(patch, key)
        if not scores:
            return HatchMatch()
        names = sorted(scores, key=scores.get, reverse=True)
        first = names[0]
        second = names[1] if len(names) > 1 else None
        second_score = scores.get(second, 0.)
        margin = scores[first]-second_score
        reason = ""
        if signs:
            reason = "исходный выбор модели расходится с составом штриховки"
        elif scores[first] < .25 or margin < .05:
            reason = "мало голосов за первый вариант или близкие оценки"
        return HatchMatch(name=first, score=scores[first], runner_up=second, runner_up_score=second_score,
                          margin=margin, accepted=True, legend_checks=signs, original_vote=original, review_reason=reason)
    if method == "symbols":
        return match_symbols(patch, symbol_templates(key))
    if method == "overlap":
        return overlap_match(overlap_scores(patch, key))
    raise ValueError(f"Неизвестный способ сравнения штриховки: {method}")


def refresh_hatch_contacts(image, well, contacts):
    """Пересчитать машинную подсказку, если изменилась область слоя между подошвами."""
    start = well["mouth_px"][1]
    for contact in sorted(contacts, key=lambda row: row["y"]):
        end = contact["y"]
        if not start < end <= well["bottom_px"][1]:
            continue
        evidence = contact.get("hatch_match")
        if not evidence or not automatic_rock(contact):
            start = end
            continue
        previous = start
        start = end
        key, method = evidence["legend"], evidence["method"]
        check_inclusions = key == "appendix22" and method == "synthetic"
        checked = not check_inclusions or "printed_inclusions" in evidence
        crowded=False
        if evidence.get("sampling") == "between_contacts":
            geometry = [previous,end,*well["mouth_px"],*well["bottom_px"]]
            geometry.extend(well.get("hatch_neighbor_axes_px",()))
            if checked and geometry == evidence.get("geometry_px"):
                continue
            local = crowded_ornament(image,well,previous,end)
            crowded = local is not None
            patch, box = local if crowded else interval_ornament(image,well,previous,end)
            evidence["geometry_px"] = geometry
        else:
            box = list(layer_patch_box(image, well, previous, end))
            if checked and box == evidence.get("region_px"):
                continue
            left, top, right, bottom = box
            patch = image[top:bottom,left:right]
        clean, sample_box = clean_tectonic_patch(patch, box, well.get("overlays", ()), return_box=True)
        match = match_hatch(clean,key,method)
        if check_inclusions:
            from section_legend_evidence import remove_printed_inclusions
            host, inclusions = remove_printed_inclusions(clean)
            evidence["printed_inclusions"] = list(inclusions)
            if inclusions:
                host_match = match_hatch(host, key, method)
                if host_match.accepted and host_match.score > match.score:
                    match = host_match
        if crowded and method=="synthetic":
            from section_legend_evidence import _pattern
            symbols=match_hatch(clean,key,"symbols")
            marks,_=_pattern(clean,require_separation=True)
            agreement=bool(match.name and match.name==symbols.name and max(marks.values(),default=0)>=3
                           and (symbols.accepted or (symbols.score>=.78 and symbols.margin>=.035)))
            match=replace(match,accepted=agreement,review_reason="" if agreement else
                          "Способы сравнения штриховки не подтвердили одну породу на чистом фланге")
            evidence["flank_check"]={"candidate":symbols.name,"score":round(symbols.score,5),"marks":marks}
        else:
            evidence.pop("flank_check",None)
        source = f"{ROCK_METHODS[method]} · приложение {key.removeprefix('appendix')}"
        if evidence.get("printed_inclusions"):
            source += " · включения по легенде: " + ", ".join(evidence["printed_inclusions"])
        if clean is not patch:
            source += " · учтена зона тектонического нарушения"
            evidence["sample_region_px"] = list(sample_box)
        else:
            evidence.pop("sample_region_px",None)
        if match.name:
            if method == "synthetic":
                source += f" · доля голосов {match.score:.0%}, отрыв {match.margin*100:.1f} п.п."
                if match.legend_checks:
                    source += " · по легенде совпали " + ", ".join(match.legend_checks)
            else:
                source += f" · сходство {match.score:.0%}, отрыв {match.margin:.0%}"
        if not match.accepted or match.review_reason:
            source += " · требуется сверка"
        if match.legend_checks:
            evidence["legend_checks"] = list(match.legend_checks)
            evidence["original_vote"] = list(match.original_vote)
        else:
            evidence.pop("legend_checks", None)
            evidence.pop("original_vote", None)
        evidence.update(region_px=box, candidate=match.name, score=round(match.score,5),
                        alternative=match.runner_up, alternative_score=round(match.runner_up_score,5),
                        accepted=bool(match.accepted), review_reason=match.review_reason)
        contact.update(lithology=match.name if match.accepted else None, source=source)


def hatch_contacts(image, well, floors, key, method):
    # На самом учебном JPG напечатана ссылка на приложение 23.
    key = current_legend(key)
    sampling = {"sampling":"between_contacts"} if method == "synthetic" else {}
    contacts = [{"y":end, "hatch_match":{"method":method,"legend":key,**sampling}} for end in sorted(set(floors))
                if well["mouth_px"][1] < end <= well["bottom_px"][1]]
    refresh_hatch_contacts(image, well, contacts)
    return contacts


def texture(gray):
    # Градиенты штрихов сохраняют ориентацию при изменении яркости бумаги.
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    strength, angles = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = (angles.astype(int) % 180) // 15
    counts = np.bincount(bins.ravel(), weights=strength.ravel(), minlength=12)
    return np.sqrt(counts / max(1, counts.sum()))


@lru_cache(maxsize=1)
def catalog():
    names = LEGEND.read_text(encoding="utf-8").splitlines()
    atlas = cv2.imdecode(np.frombuffer(LEGEND.with_suffix(".png").read_bytes(), np.uint8), 0)
    return names, np.stack([texture(row) for row in np.vsplit(atlas, len(names))])


def hatch_features(patch):
    if not patch.size:
        patch = np.full((2, 2, 3), 255, np.uint8)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gray[np.ptp(patch, axis=2) > 28] = 255
    ink = np.uint8(gray < 185)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    sizes = np.histogram(widths, (1, 4, 10, 22, np.inf))[0] * (1000 / gray.size)
    return np.r_[texture(gray), ink.mean(), ink.any(axis=0).mean(), ink.any(axis=1).mean(),
                 (patch < 247).mean(axis=(0, 1)), sizes]


def curve_features(color, offsets, image_width):
    mask = color > 20
    # Широкая заливка или контур рудного тела не дают отсчёта тонкой кривой.
    samples = [np.median(offsets[row]) for row in mask if 0 < row.sum() < 32]
    if not samples:
        return np.zeros(8)
    values = np.asarray(samples) * (5000 / image_width)
    q = np.quantile(values, (.1, .25, .5, .75, .9))
    roughness = np.abs(np.diff(values)).mean() if len(values) > 1 else 0
    return np.r_[len(values)/len(mask), np.log1p(q), np.log1p(q[-1]-q[0]), np.log1p(roughness)]


def interval_features(image, well, start, end, m_per_px):
    x1, top = well["mouth_px"]
    x2, bottom = well["bottom_px"]
    height, width = image.shape[:2]
    middle = (start+end)/2
    radius = max(1, (end-start)*.40)
    a = min(height-1, max(0, round(middle-radius)))
    b = min(height, max(a+1, round(middle+radius)+1))
    center = round(x1 + (x2-x1)*(middle-top)/(bottom-top))
    patch = image[a:b, max(0,center-120):max(0,center-3)]
    rows = np.arange(a,b)
    axis = np.rint(x1+(x2-x1)*(rows-top)/(bottom-top)).astype(int)
    offsets = np.arange(1,min(260,max(65,round(width*.05))))
    band = image[rows[:,None], np.clip(axis[:,None]+offsets, 0, width-1)].astype(np.int16)
    blue, green, red = cv2.split(band)
    return np.r_[hatch_features(patch), curve_features(red-np.maximum(blue,green), offsets, width),
                 curve_features(green-np.maximum(blue,red), offsets, width),
                 np.log1p((end-start)*m_per_px), (middle-top)/(bottom-top), start==top]


def sample_features(image, well, start, end, profile_scale=None):
    top, bottom = well["mouth_px"][1], well["bottom_px"][1]
    if not top <= start < end <= bottom:
        raise ValueError("Границы слоя выходят за пределы ствола.")
    # Если у скважины нет глубины, масштаб рисунка приближён по ширине исходного образца.
    m_per_px = vertical_scale(well,profile_scale) or 50/394*4859/image.shape[1]
    reach = 2.5/m_per_px
    above = interval_features(image, well, max(start,end-reach), end, m_per_px)
    below = interval_features(image, well, end, min(bottom,end+reach), m_per_px)
    return np.r_[above, below]


def sample_readings(image, well, start, end, profile_scale=None, radius=0):
    """Прочитать интервал на исходной строке и вокруг неё в пределах ширины штриха."""
    readings = [sample_features(image, well, start, end, profile_scale)]
    top, bottom = well["mouth_px"][1], well["bottom_px"][1]
    for step in range(1, radius+1):
        for offset in (-step, step):
            upper = top if start == top else max(top, start+offset)
            lower = min(bottom, end+offset)
            if upper < lower:
                readings.append(sample_features(image, well, upper, lower, profile_scale))
            else:
                readings.append(readings[0])
    return np.stack(readings)


@lru_cache(maxsize=1)
def sample_model():
    with np.load(SAMPLE_CATALOG, allow_pickle=False) as data:
        if int(data["version"]) not in (2, 3):
            raise ValueError("Неизвестный формат модели пород.")
        return {key: data[key] for key in data.files}


def sample_catalog():
    model = sample_model()
    return model["names"], model["numbers"], model["vectors"]


def sample_neighbor_vote(readings, samples, labels, mean, deviation, weights):
    samples = np.clip((samples-mean)/deviation, -6, 6)
    queries = np.clip((np.asarray(readings)-mean)/deviation, -6, 6)
    # Варианты одного интервала дают равный вклад в расстояние до каждого образца.
    distance = np.zeros((len(queries), len(samples)))
    for alternative in queries.transpose(1, 0, 2):
        distance += np.square(alternative[:, None]-samples) @ weights
    distance /= queries.shape[1]*weights.sum()
    classes = np.unique(labels)
    nearest = np.argsort(distance, axis=1, kind="stable")[:,:7]
    votes = 1/(np.take_along_axis(distance, nearest, axis=1)+.1)
    scores = (votes[:,:,None] * (labels[nearest,None] == classes)).sum(axis=1)
    return classes[scores.argmax(axis=1)]


def sample_fold(number, model):
    return next((i for i, n in enumerate(model["folds"]) if n == str(number)), 0)


def predict_sample_features(vectors, number, model=None):
    model = sample_model() if model is None else model
    fold = sample_fold(number, model)
    train = model["numbers"] != str(number)
    queries = np.atleast_2d(vectors)
    if queries.ndim == 2:
        queries = queries[:, None, :]
    radius = int(model["radius_px"][fold]) if "radius_px" in model else 0
    return sample_neighbor_vote(queries[:, :1+2*radius], model["vectors"][train], model["names"][train],
                                model["means"][fold], model["deviations"][fold], model["weights"][fold])


def suggest_sample(image, well, profile_scale=None):
    start = well["mouth_px"][1]
    floors, vectors = [], []
    model = sample_model()
    fold = sample_fold(well["number"], model)
    radius = int(model["radius_px"][fold]) if "radius_px" in model else 0
    for end in sorted(set(well.get("contact_candidates_px", []))):
        if not start < end <= well["bottom_px"][1]:
            continue
        vectors.append(sample_readings(image, well, start, end, profile_scale, radius))
        floors.append(end)
        start = end
    if not vectors:
        return []
    names = predict_sample_features(vectors, well["number"])
    return [{"y": end, "lithology": str(name), "source": "Обученная модель по интервалам Разрез_1.xlsx"}
            for end, name in zip(floors, names)]


def legend_contacts(image, well):
    names, vectors = catalog()
    x1, top = well["mouth_px"]
    x2, bottom = well["bottom_px"]
    height, width = image.shape[:2]
    contacts = []
    prev = top
    for y in sorted(set(well.get("contact_candidates_px", []))):
        if not top < y <= bottom:
            continue
        middle = (prev + y) / 2
        x = round(x1 + (x2-x1) * (middle-top) / (bottom-top))
        prev_edge, prev = prev, y
        patch = image[max(0, round(prev_edge)+2):min(height, round(y)-1), max(0, x-110):max(0, x-5)]
        if patch.shape[0] < 6 or patch.shape[1] < 12:
            continue
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        gray[np.ptp(patch, axis=2) > 40] = 255
        if (gray < 200).sum() < 8:
            continue
        scores = vectors @ texture(gray)
        contacts.append({"y": y, "lithology": names[int(np.argmax(scores))],
                         "source": "Подсказка по штриховке, приложение 10"})

    return contacts


def without_horizon_candidates(well):
    """Keep drawn scale references out of the automatic lithology intervals."""
    candidates = well.get("contact_candidates_px", [])
    excluded = set()
    x1, top = well["mouth_px"]
    x2, bottom = well["bottom_px"]
    for anchor in well.get("height_references", []):
        lx1, ly1, lx2, ly2 = anchor["line_px"]
        if lx1 >= lx2:
            continue
        slope = (ly2-ly1)/(lx2-lx1)
        start = ly1 + slope*(x1-lx1) - top
        span = bottom-top - slope*(x2-x1)
        if not 0 < start < span:
            continue
        t = start/span
        if not lx1 <= x1 + t*(x2-x1) <= lx2:
            continue
        y = top + t*(bottom-top)
        nearest = min(candidates, key=lambda contact: abs(contact-y), default=None)
        if nearest is not None and abs(nearest-y) <= 3:
            excluded.add(nearest)
    return [candidate for candidate in candidates if candidate not in excluded]


def classify_floors(image, well, floors, legend, rock_method, profile_scale=None):
    """Определить названия при заданных подошвах, включая границы соседних ручных слоёв."""
    legend = current_legend(legend)
    if legend not in LEGENDS:
        raise ValueError("Выберите каталог образцов пород.")
    if rock_method not in ROCK_METHODS:
        raise ValueError("Неизвестный классификатор пород.")
    if well.get("overlay_legend") != legend:
        well = well | {"overlays":detect_tectonics(image,well,legend),"overlay_legend":legend}
    rock_method = resolve_rock_method(legend, rock_method)
    if rock_method != "model":
        return hatch_contacts(image, well, floors, legend, rock_method)
    draft = well | {"contact_candidates_px": floors}
    if legend in SOURCES:
        return contacts_for_legend(image, draft, legend)
    return legend_contacts(image, draft)


def automatic_rock(contact):
    if "rock_reviewed" in contact:
        return not contact["rock_reviewed"]
    source = contact.get("source") or ""
    if source.startswith("Проверено пользователем"):
        return False
    return bool(contact.get("hatch_match") or (not source and not contact.get("lithology"))
                or source.startswith(("Модель штриховок", "Подсказка по штриховке", "Обученная модель по интервалам")))


def _bottom_flank(patch, legend, method):
    """Машинная гипотеза только при видимом повторении нейтрального знака."""
    from section_legend_evidence import _pattern
    counts,_ = _pattern(patch,require_separation=True)
    if max(counts.values(),default=0) < 2:
        return {"marks":counts,"candidate":None,"accepted":False}
    if method=="model":
        if legend in SOURCES:
            name=predict(patch,legend)
        else:
            names,vectors=catalog()
            name=names[int(np.argmax(vectors @ texture(patch.max(axis=2))))]
        return {"marks":counts,"candidate":name,"accepted":bool(name)}
    match=match_hatch(patch,legend,method)
    accepted=match.accepted and (method!="synthetic" or (match.score>=.25 and match.margin>=.05))
    return {"marks":counts,"candidate":match.name,"alternative":match.runner_up,
            "score":round(match.score,5),"margin":round(match.margin,5),"accepted":bool(accepted)}


def _bottom_compound_rock(flanks,legend):
    from collections import Counter
    from section_legend_evidence import compound_rock
    counts=Counter()
    supporting=0
    for flank in flanks:
        signs=flank.get("compound_marks",{})
        if signs:
            supporting+=1
            counts.update(signs)
    if sum(counts.values())<(2 if supporting>1 else 3):
        return None
    if not any(f.get("near_compound_marks") for f in flanks):
        return None
    name=compound_rock(counts,legend)
    if name and any(f["candidate"] and f["candidate"]!=name and not f.get("compound_marks") for f in flanks):
        return None
    return name


def _bottom_winding_rock(image, well, top, bottom, legend, overlays):
    """Проверить редкие S поверх знаков фундамента, включая знаки, обрезанные забоем."""
    from section_legend_evidence import winding_strokes, winding_rock
    name = winding_rock(legend)
    if not name:
        return None, []
    mx, my = well["mouth_px"]
    bx, by = well["bottom_px"]
    axis = mx + (bx-mx) * ((top+bottom)/2-my)/(by-my)
    radius = min(140, max(35, round(.030*image.shape[1])))
    observations = []
    for side, patch, box in bottom_ornaments(image, well, top, bottom, wide=True):
        clean, box = clean_tectonic_patch(patch, box, overlays, return_box=True)
        for x, full in winding_strokes(clean):
            observations.append({"side": side, "x_px": box[0]+x, "complete": full})
    near = {sign["side"] for sign in observations if abs(sign["x_px"]-axis) <= radius}
    if len(near) == 2 and len(observations) >= 3 and any(sign["complete"] for sign in observations):
        return name, observations
    return None, []


def classify_bottom_interval(image, well, legend, method="auto"):
    """Описать наблюдаемую породу от последнего контакта до физического конца ствола."""
    mouth,bottom=well["mouth_px"][1],well["bottom_px"][1]
    top=max((row["y"] for row in well.get("contacts",[]) if mouth<row["y"]<=bottom),default=mouth)
    if top>=bottom:
        return None
    bounds={"top_y_px":top,"bottom_y_px":bottom}
    previous=well.get("bottom_interval")
    if previous and not automatic_rock(previous):
        manual=previous | bounds
        if any(previous.get(k)!=v for k,v in bounds.items()):
            manual["review_reason"]="Границы интервала изменены после ручной проверки"
        return manual
    legend=current_legend(legend)
    method=resolve_rock_method(legend,method)
    flanks=[]
    if image is not None and legend in LEGENDS and method in ROCK_METHODS:
        overlays=well.get("overlays",())
        if well.get("overlay_legend")!=legend:
            overlays=detect_tectonics(image,well,legend)
        for side,patch,box in bottom_ornaments(image,well,top,bottom):
            clean,box=clean_tectonic_patch(patch,box,overlays,return_box=True)
            flank={"side":side,"region_px":box,**_bottom_flank(clean,legend,method)}
            if method in ("synthetic","symbols"):
                from section_legend_evidence import _compound_ornament, has_gravel_mixture, has_oblique_ruling
                signs,other=_compound_ornament(clean)
                if signs and other<=sum(signs.values()):
                    flank["compound_marks"]=signs
                if has_gravel_mixture(clean):
                    flank["gravel_mixture"]=True
                l,t,r,b=box
                mx,my=well["mouth_px"]
                bx,by=well["bottom_px"]
                axis=mx+(bx-mx)*((t+b)/2-my)/(by-my)
                radius=round(np.clip(.016*image.shape[1],32,75))
                a,z=max(l,round(axis)-radius),min(r,round(axis)+radius)
                if z-a>=14:
                    near=clean[:,a-l:z-l]
                    flank["near_compound_marks"]=_compound_ornament(near)[0]
                    if near.shape[0] <= 40 and has_oblique_ruling(near):
                        flank["near_oblique_ruling"]=True
                    if flank.get("gravel_mixture"):
                        flank["near_gravel_mixture"]=has_gravel_mixture(near)
                    if method=="synthetic":
                        local=_bottom_flank(near,legend,method)
                        if local["candidate"] and local["accepted"] and local["score"]>=.4:
                            symbols=match_hatch(near,legend,"symbols")
                            local["confirmed"]=symbols.accepted and symbols.name==local["candidate"]
                        flank["near_axis"]=local
            flanks.append(flank)
    votes=[flank for flank in flanks if flank["candidate"]]
    names={f["candidate"] for f in votes}
    name=_bottom_compound_rock(flanks,legend)
    if len(flanks)==2 and all(f.get("gravel_mixture") for f in flanks) and any(f.get("near_gravel_mixture") for f in flanks):
        from section_legend_evidence import gravel_mixture_rock
        name=gravel_mixture_rock(legend) or name
    ruled_name = None
    if not name and len(flanks)==2 and all(f.get("near_oblique_ruling") for f in flanks):
        from section_legend_evidence import ruling_rock
        ruled_name = ruling_rock(legend)
        if ruled_name and not any(f["accepted"] and f["candidate"] != ruled_name for f in votes):
            name = ruled_name
    local=[f["near_axis"] for f in flanks if f.get("near_axis",{}).get("candidate")]
    close_agreement=len(local)==2 and len({f["candidate"] for f in local})==1 and any(f.get("confirmed") for f in local)
    winding_name, winding_marks = None, []
    if (method == "synthetic" and image is not None and legend in LEGENDS and bottom-top <= 42
            and len(flanks) == 2 and not close_agreement and not name
            and not (len(votes) == 2 and len(names) == 1 and all(f["accepted"] for f in votes))):
        winding_name, winding_marks = _bottom_winding_rock(image, well, top, bottom, legend, overlays)
        name = winding_name
    if close_agreement:
        name=local[0]["candidate"]
        reason=""
    elif name:
        reason=""
    elif len(names)>1:
        reason="Штриховка по сторонам ствола даёт разные породы"
    elif not votes:
        reason="Нет читаемого повторяющегося орнамента"
    else:
        accepted=[f for f in votes if f["accepted"]]
        # Единственный доступный фланг должен содержать несколько разнесённых
        # знаков. У синтетической модели слабые голоса оставляем как подсказку.
        if accepted and (len(votes)>1 or any(max(f["marks"].values())>=3 and
                          (method!="synthetic" or (f["score"]>=.4 and f["margin"]>=.12)) for f in accepted)):
            name=votes[0]["candidate"]
        reason="" if name else "Недостаточно согласованных признаков породы"
    source="До забоя · "+ROCK_METHODS.get(method,"Штриховка")
    if winding_name:
        source+=" · повторяющийся знак S из легенды по обе стороны ствола"
    elif name and name == ruled_name:
        source+=" · параллельная штриховка по обе стороны ствола"
    elif name and name not in names:
        source+=" · по составным знакам легенды"
    if reason:
        source+=" · требуется сверка"
    evidence={"sampling":"bottom_interval","legend":legend,"method":method,"flanks":flanks,"review_reason":reason}
    if winding_marks:
        evidence["winding_marks"] = winding_marks
    return bounds | {"lithology":name,"source":source,"rock_reviewed":False,"hatch_match":evidence}


def upgrade_bottom_intervals(project,image):
    """Дополнить только старые скважины. Забой не добавляется в геологические контакты."""
    updated=False
    for profile in project["profiles"]:
        for well in profile["wells"]:
            if "bottom_interval" not in well:
                well["bottom_interval"]=classify_bottom_interval(image,well,project.get("legend"),project.get("rock_method") or "auto")
                updated=True
    return updated


def reclassified_contacts(image, well, legend, method, scale=None):
    """Вернуть новые автоматические названия, сохраняя ручную разметку и порядок строк."""
    existing = well.get("contacts", [])
    if not existing and not well.get("interpretation") and well.get("contact_candidates_px"):
        floors = automatic_floors(image, well, legend)
        fresh = classify_floors(image, well, floors, legend, method, scale)
        return fresh, len(fresh), sum(bool(c.get("lithology")) for c in fresh)
    if not any(automatic_rock(c) for c in existing):
        return list(existing), 0, 0
    proposed = {c["y"]: c for c in classify_floors(image,well,[c["y"] for c in existing],legend,method,scale)}
    updated = []
    checked = changed = 0
    for row in existing:
        if not automatic_rock(row):
            updated.append(row)
            continue
        fresh = dict(row)
        fresh.pop("hatch_match", None)
        prediction = proposed.get(row["y"])
        if prediction is None:
            prediction = {"lithology": None, "source": ROCK_METHODS[method]+" · требуется сверка"}
        fresh.update(prediction, rock_reviewed=False)
        checked += 1
        changed += row.get("lithology") != fresh["lithology"]
        updated.append(fresh)
    return updated, checked, changed


def automatic_floors(image, well, legend):
    floors = traced_floors(image, well, well.get("contact_candidates_px", []))
    overlays = well.get("overlays") if well.get("overlay_legend")==legend else None
    if overlays is None:
        overlays = overlays_for_well(image,well,current_legend(legend))
    return confirmed_color_floors(image,well,current_legend(legend),floors,overlays)


def suggestions(image, well, profile_scale=None, engine=None, bounds=None, legend="appendix10", rock_method="auto"):
    legend = current_legend(legend)
    floors = automatic_floors(image, well, legend)
    contacts = classify_floors(image, well, floors, legend, rock_method, profile_scale)
    intervals = ore_contours(image, well, profile_scale, legend)
    labels = interval_labels(image, engine, well, bounds) if engine is not None else []
    return contacts, reconcile_intervals(labels, intervals, vertical_scale(well,profile_scale),
                                         use_printed_grade=legend == "appendix9", legend=legend)


def interpret_profile(image, wells, engine, bounds, key, vertical_scale=None, rock_method="auto"):
    key = current_legend(key)
    nearby_hatch_axes(image.shape[1],wells)
    for well in wells:
        overlays = overlays_for_well(image,well,key)
        draft = well | {"overlays":overlays, "overlay_legend":key}
        contacts, ore = suggestions(image,draft,vertical_scale,engine,bounds,key,rock_method)
        well.update(contacts=contacts,ore_intervals=ore,overlays=overlays,overlay_legend=key,
                    interpretation=f"Автоматическая интерпретация · {LEGENDS[key]}")
        if key in CONTOUR_LEGENDS:
            well["ore_contour_revision"] = CONTOUR_REVISION
        well["bottom_interval"]=classify_bottom_interval(image,well,key,rock_method)


def _fallback_ore(image, well, engine, bounds, key, profile_scale, *, printed_reference=False):
    """Строка опробования относится к номеру ствола; цвет сравниваем отдельно."""
    number = str(well.get("number") or "").strip()
    labels = interval_labels(image, engine, well, bounds) if engine is not None and number else []
    depth = well.get("depth_m")
    if depth is not None and depth > 0:
        labels = [r for r in labels if r["bottom_depth_m"] <= depth + .035]
    scale = vertical_scale(well, profile_scale)
    crossings = color_crossings(image, well)
    contours, uncertain = [], []
    for crossing in crossings:
        if scale:
            row = measured_crossing(crossing, well["mouth_px"][1], scale, key)
            if row["bottom_depth_m"] > row["top_depth_m"]:
                contours.append((crossing, row))
                continue
        uncertain.append(crossing)

    # У одной подписанной линзы видимые красные полосы иногда образуют два
    # отдельных пересечения (кровлю и подошву). Считаем подпись один раз.
    # Глубины в печати заданы по стволу, у контура — по вертикали. Для
    # привязки используем одинаковую координату глубины вдоль скважины.
    height = well["bottom_px"][1] - well["mouth_px"][1]
    label_scale = depth / height if depth and height > 0 else scale
    tolerance = max(.5, 6 * (label_scale or 0))
    comparable = []
    separate = []
    for crossing, row in contours:
        roof = (crossing["y1"] - well["mouth_px"][1]) * label_scale
        floor = (crossing["y2"] - well["mouth_px"][1]) * label_scale
        nearby = [i for i, label in enumerate(labels)
                  if roof < label["bottom_depth_m"] + tolerance and floor > label["top_depth_m"] - tolerance]
        if not nearby:
            if key in CONTOUR_LEGENDS and (printed_reference or crossing.get("contour_support")):
                row["review_issue"] = "Интервал определён по цветовому контуру; требуется проверка его значения."
                separate.append(row)
            else:
                uncertain.append(crossing)
        else:
            comparable.append({"top_depth_m": roof, "bottom_depth_m": floor, "measured": row})

    matches = strict_contour_matches(labels, comparable, tolerance)
    detected = []
    for i, label in enumerate(labels):
        entry = dict(label, category=None, source="Подпись под стволом")
        if i in matches:
            contour = matches[i]["measured"]
            entry.update(contour_top_y_px=contour["contour_top_y_px"], contour_bottom_y_px=contour["contour_bottom_y_px"],
                         contour_top_m=contour["top_depth_m"], contour_bottom_m=contour["bottom_depth_m"],
                         contour_category=contour["category"], category=contour["category"],
                         source="Подпись под стволом и цветной контур")
        grade_checked = confirmed_label_grade(label)
        if key == "appendix9" and grade_checked:
            entry["category"] = ">=0.01" if label["grade_percent"] >= .01 else "<0.01"
        entry["review_issue"] = "Требуется сверка категории оруднения с обозначениями оригинала."
        if not grade_checked:
            entry["review_issue"] += " Печатное содержание не подтверждено мощностью и метропроцентом."
        detected.append(entry)
    replace_automatic_ore(well, detected + separate)
    well["ore_candidates_px"] = [{"top_y_px": round(c["y1"], 2), "bottom_y_px": round(c["y2"], 2),
                                  "color": c["color"]} for c in uncertain]

    if well["ore_intervals"]:
        status, reason = "detected", "Есть рудные интервалы; источник и границы указаны для каждой строки."
    elif uncertain:
        status, reason = "insufficient_evidence", "Есть цветные пересечения без подтверждённой рудной интерпретации."
    elif engine is None or not number or well["bottom_px"][1]+3 >= (bounds[3] if bounds else image.shape[0]):
        status, reason = "insufficient_evidence", "Подписи опробования для этой скважины проверить не удалось."
    else:
        status, reason = "no_evidence", "Подписей опробования и распознаваемых пересечений рудных тел не найдено."
    well["ore_search"] = {"status": status, "reason": reason, "candidate_count": len(uncertain)}


def _alternative_catalog_rock(image, row, alternative):
    evidence = row.get("hatch_match") or {}
    box = evidence.get("sample_region_px") or evidence.get("region_px")
    if not box:
        return
    left, top, right, bottom = map(int, box)
    other = match_hatch(image[top:bottom,left:right], alternative, "synthetic")
    if (other.name and other.name != row.get("lithology") and other.accepted
            and other.score >= .25 and other.margin >= .05):
        evidence["alternative_catalog"] = {"legend": alternative, "candidate": other.name, "score": round(other.score, 5)}
        appendix = alternative.removeprefix("appendix")
        row["source"] += f" · вариант по приложению {appendix}: {other.name} · требуется сверка"


def interpret_fallback_profile(image, wells, ocr, area, selection, profile_scale=None, rock_method="auto"):
    """Разобрать профиль с рабочей гипотезой легенды, сохранив ручные интервалы."""
    key = selection["legend"]
    if key not in LEGENDS:
        raise ValueError("Каталог не содержит выбранную резервную легенду.")
    basis = selection.get("basis")
    alternative = None
    if basis == "hatches" and selection.get("confidence") == "low":
        alternative = next((r["legend"] for r in selection.get("scores", ()) if r["legend"] != key), None)
    basis_text = {"printed_legend_reference": "по ссылке на легенду в чертеже",
                  "default": "по умолчанию, недостаточно образцов орнамента"}.get(basis, "по орнаменту")
    nearby_hatch_axes(image.shape[1], wells)
    for well in wells:
        overlays = overlays_for_well(image, well, key)
        well.update(overlays=overlays, overlay_legend=key)
        # У старых ручных границ может отсутствовать поле source.
        manual = [c for c in well.get("contacts", []) if not automatic_rock(c)
                  or not c.get("source") and not c.get("hatch_match") and "rock_reviewed" not in c]
        floors = [c["y"] for c in well["contacts"]] if manual else automatic_floors(image, well, key)
        manual_at = {c["y"]: c for c in manual}
        proposed = {c["y"]: c for c in classify_floors(image, well, floors, key, rock_method, profile_scale)}
        contacts = []
        for y in sorted(set(floors)):
            if y in manual_at:
                contacts.append(manual_at[y])
                continue
            row = proposed.get(y, {"y": y, "lithology": None, "source": "Подошва по линии контакта"})
            row["rock_reviewed"] = False
            if alternative:
                _alternative_catalog_rock(image, row, alternative)
            contacts.append(row)
        well["contacts"] = contacts
        well["bottom_interval"] = classify_bottom_interval(image, well, key, rock_method)
        well["interpretation"] = f"Каталог выбран {basis_text} · {LEGENDS[key]}"
        reason = "Линии контактов прослежены на разрезе. Названия пород требуют сверки с легендой оригинала."
        if not contacts:
            reason = "Внутренние границы не подтверждены. Показан вскрытый интервал от устья до забоя."
        well["layer_search"] = {"status": "detected" if contacts else "undivided", "reason": reason}
        _fallback_ore(image, well, ocr, area, key, profile_scale, printed_reference=basis == "printed_legend_reference")


def upgrade_overlays(project, image):
    """Дополнить старый JSON, заново читая только затронутые автоматические породы."""
    key = current_legend(project.get("legend"))
    if key not in LEGENDS:
        return False
    updates = []
    for profile in project["profiles"]:
        for well in profile["wells"]:
            if well.get("overlay_legend") == key and "overlays" in well:
                continue
            overlays = overlays_for_well(image,well,key)
            draft = well | {"overlays":overlays,"overlay_legend":key}
            if any(row["kind"]=="tectonic" for row in (*well.get("overlays",()),*overlays)):
                contacts,_,_ = reclassified_contacts(image,draft,key,project.get("rock_method") or "model",
                                                       profile.get("vertical_m_per_px"))
                draft["contacts"] = contacts
            updates.append((well,draft))
    for well,draft in updates:
        well.update(draft)
    return bool(updates)


def uses_retired_catalog(project):
    return project.get("legend") == "sample_xlsx" or any(
        automatic_rock(contact) and "Разрез_1.xlsx" in (contact.get("source") or "")
        for profile in project["profiles"] for well in profile["wells"] for contact in well.get("contacts",[])
    )


def migrate_sample_project(project, image):
    """Обновить машинные названия в памяти. Ручные названия и пиксельные координаты сохраняются."""
    method = project.get("rock_method") or "auto"
    if method == "model":
        method = "auto"
    updates = [(well, reclassified_contacts(image,well,"appendix23",method,profile.get("vertical_m_per_px")))
               for profile in project["profiles"] for well in profile["wells"]]
    changed = 0
    for well,(rows,checked,different) in updates:
        well["contacts"] = rows
        if checked:
            well["interpretation"] = "Пересчитано по легенде приложения 23"
        changed += different
    project.update(legend="appendix23",rock_method=method)
    upgrade_overlays(project,image)
    return changed

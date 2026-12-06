"""Подписи рудных интервалов под стволом. Первые две величины — глубины от устья."""

import re
from decimal import Decimal

import cv2
import numpy as np


def parse_interval(text):
    normalized = text.translate(str.maketrans({",": ".", "–": "-", "—": "-", "−": "-", "一": "-"}))
    fields = re.fullmatch(r"\s*(\d+\.\d+)\s*-\s*(\d+\.\d+)\s*-\s*(\d+\.\d+)\s*-\s*(\d+\.\d+)\s*-\s*(\d+\.\d+)\s*", normalized)
    if fields is None:
        return None
    top, bottom, thickness, percent, product = map(Decimal, fields.groups())
    if bottom <= top or thickness <= 0 or abs(bottom-top-thickness) > Decimal(".035"):
        return None
    return {"top_depth_m": float(top), "bottom_depth_m": float(bottom), "thickness_m": float(thickness),
            "grade_percent": float(percent), "metal_thickness": float(product), "label_text": text}


def line_ocr(engine, gray):
    h, w = gray.shape
    scale = 23/h
    line = cv2.resize(gray, (max(1, round(w*scale)), 23), interpolation=cv2.INTER_CUBIC)
    line = cv2.copyMakeBorder(line, 2, 2, 5, 5, cv2.BORDER_CONSTANT, value=255)
    result, _ = engine(line)
    return "".join(text for _, text, quality in result or [] if float(quality) >= .65)


def complete_row(gray, box):
    """Include neighboring number groups on a line split at a dash."""
    x, y, w, h = box
    band = gray[max(0, y-2):y+h+2]
    columns = np.flatnonzero((band < 170).any(axis=0))
    for group in np.split(columns, np.flatnonzero(np.diff(columns) > h) + 1):
        if not len(group) or group[0] > x+3 or group[-1] < x+w-4:
            continue
        left, right = int(group[0]), int(group[-1])+1
        if left < x-3 or right > x+w+3:
            return band[:, max(0, left-3):right+3], (left, y, right-left, h)
    return None


def rows_below_header(gray, box):
    """Read continuous printed baselines, including rows split into several OCR boxes."""
    x, y, w, h = box
    center = x+w//2
    start = y+h
    left = max(0, center-14*h)
    window = gray[start:, left:center+14*h+1]
    ink = window < 170
    occupied = np.flatnonzero(ink.sum(axis=1) >= max(3, h//5))
    previous = 0
    for band in np.split(occupied, np.flatnonzero(np.diff(occupied) > 2)+1):
        if not len(band) or band[0]-previous > 2*h:
            break
        top, bottom = int(band[0]), int(band[-1])+1
        if bottom-top < .40*h:
            continue
        if bottom-top > 1.8*h:
            break
        columns = np.flatnonzero(ink[top:bottom].any(axis=0))
        groups = [g for g in np.split(columns, np.flatnonzero(np.diff(columns) > h)+1)
                  if len(g) and g[-1]-g[0] >= 9*h]
        if not groups:
            break
        group = min(groups, key=lambda g: abs(left+(g[0]+g[-1])/2-center))
        if abs(left+(group[0]+group[-1])/2-center) > 3*h:
            break
        x1, x2 = left+int(group[0]), left+int(group[-1])+1
        yield x1, start+top, x2-x1, bottom-top
        previous = bottom


def interval_labels(image, engine, well, bounds):
    height, width = image.shape[:2]
    left, top, right, bottom = bounds or (0, 0, width, height)
    x, y = well["bottom_px"]
    reach = max(160, min(520, round(width*.095)))
    left, right = max(left, x-reach), min(right, x+reach+1)
    top = max(top, y+3)
    if top >= bottom or right <= left:
        return []
    gray = cv2.cvtColor(image[top:bottom,left:right], cv2.COLOR_BGR2GRAY)
    ink = cv2.inRange(gray, 0, 170)
    words = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 10), np.uint8))
    contours, _ = cv2.findContours(words, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = sorted((cv2.boundingRect(c) for c in contours), key=lambda box: box[1])
    boxes = [(a,b,w,h) for a,b,w,h in boxes if 6<=h<=60]
    labels = []
    active_y = None
    header_x = None
    headers = []
    for a,b,w,h in boxes:
        crop = gray[max(0,b-2):b+h+2,max(0,a-3):a+w+3]
        center = a + w/2
        if 1.15*h <= w <= 9*h and abs(left+center-x) < max(36, .035*width):
            if line_ocr(engine, crop).casefold() == str(well["number"]).casefold():
                active_y, header_x = b+h, center
                headers.append((a,b,w,h))
        elif (w >= 10*h and active_y is not None and 0 <= b-active_y <= 2*h
              and abs(center-header_x) < max(36, 2.5*h)):
            row = parse_interval(line_ocr(engine, crop))
            if row is None:
                complete = complete_row(gray, (a,b,w,h))
                if complete is not None:
                    expanded, (a,b,w,h) = complete
                    row = parse_interval(line_ocr(engine, expanded))
            if row is not None:
                row["label_px"] = [left+a, top+b, w, h]
                labels.append(row)
            active_y = b+h
    for header in headers:
        for a,b,w,h in rows_below_header(gray, header):
            if any(abs(top+b-row["label_px"][1]) < h/2 for row in labels):
                continue
            crop = gray[max(0,b-2):b+h+2,max(0,a-3):a+w+3]
            row = parse_interval(line_ocr(engine, crop))
            if row:
                row["label_px"] = [left+a, top+b, w, h]
                labels.append(row)
    return labels


def confirmed_label_grade(row):
    """Check mean grade against thickness and metal-thickness at printed precision."""
    fields = re.findall(r"\d+[.,]\d+", row.get("label_text", ""))
    if len(fields) != 5:
        return False
    top, bottom, thickness, grade, product = (Decimal(v.replace(",", ".")) for v in fields)
    if grade <= 0 or min(bottom-top, thickness, product) <= 0:
        return False
    def rounding_error(value):
        return Decimal(1).scaleb(value.as_tuple().exponent)/2
    # Each printed term may have been rounded independently.
    error = (thickness * rounding_error(grade) + grade * rounding_error(thickness)
             + rounding_error(grade)*rounding_error(thickness) + rounding_error(product))
    return abs(product-thickness*grade) <= error


def strict_contour_matches(labels, contours, tolerance):
    """Сопоставить две границы и исключить неоднозначные привязки между соседними линзами."""
    candidates = []
    for label in labels:
        top, bottom = label["top_depth_m"], label["bottom_depth_m"]
        matches = []
        for i, contour in enumerate(contours):
            roof, floor = contour["top_depth_m"], contour["bottom_depth_m"]
            overlap = min(bottom, floor) - max(top, roof)
            if (max(abs(top-roof), abs(bottom-floor)) <= tolerance
                    and overlap >= .5 * min(bottom-top, floor-roof)):
                matches.append(i)
        candidates.append(matches)
    return {
        row: contours[indices[0]] for row, indices in enumerate(candidates)
        if len(indices) == 1 and sum(indices[0] in other for other in candidates) == 1
    }


def reconcile_intervals(labels, contours, scale, *, use_printed_grade=False, legend=None):
    labels = list(labels)
    unmatched = list(contours)
    combined = []
    tolerance = max(.5, (scale or 0)*6)
    matches = strict_contour_matches(labels, unmatched, tolerance) if legend == "appendix23" else None
    for index, row in enumerate(labels):
        top, bottom = row["top_depth_m"], row["bottom_depth_m"]
        if matches is not None:
            contour = matches.get(index)
        else:
            nearby = [v for v in unmatched if v["top_depth_m"] <= bottom+tolerance and v["bottom_depth_m"] >= top-tolerance]
            contour = min(nearby, key=lambda v: abs(v["top_depth_m"]+v["bottom_depth_m"]-top-bottom), default=None)
        row = dict(row, category=None, source="Подпись под стволом")
        if contour:
            unmatched.remove(contour)
            category = contour["category"]
            row.update(contour_category=category, contour_top_m=contour["top_depth_m"], contour_bottom_m=contour["bottom_depth_m"],
                       source="Подпись под стволом и цветной контур")
            for key in ("contour_top_y_px", "contour_bottom_y_px", "contour_support"):
                if key in contour:
                    row[key] = contour[key]
            grade_category = ">=0.01" if row["grade_percent"]>=.01 else "<0.01"
            # В этом приложении красная граница задаёт борт всей залежи.
            # Отдельная проба внутри неё может иметь меньшее среднее содержание.
            if legend == "appendix23" and category == ">=0.01" and confirmed_label_grade(row):
                row.update(category=category, source="Границы по подписи, бортовая категория по контуру приложения 23")
                if category != grade_category:
                    row["grade_note"] = "Среднее содержание интервала и бортовая категория залежи различаются."
            elif category != grade_category:
                row["review_issue"] = "Цвет контура и содержание в подписи требуют сверки"
            else:
                row["category"] = category
        elif use_printed_grade and confirmed_label_grade(row):
            row.update(category=">=0.01" if row["grade_percent"] >= .01 else "<0.01",
                       source="Содержание в подписи, проверено по мощности и метропроценту")
        else:
            row["review_issue"] = "Категория требует проверки контура"
        combined.append(row)
    return sorted(combined + unmatched, key=lambda row: row["top_depth_m"])

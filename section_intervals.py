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
    boxes = [(a,b,w,h) for a,b,w,h in boxes if 6<=h<=60 and abs(left+a+w/2-x)<max(36, 2.5*h)]
    labels = []
    active_y = None
    for a,b,w,h in boxes:
        crop = gray[max(0,b-2):b+h+2,max(0,a-3):a+w+3]
        if 1.15*h <= w <= 9*h:
            active_y = b+h if line_ocr(engine, crop).casefold() == str(well["number"]).casefold() else None
        elif w >= 10*h and active_y is not None and b-active_y <= 2*h:
            row = parse_interval(line_ocr(engine, crop))
            if row is not None:
                row["label_px"] = [left+a, top+b, w, h]
                labels.append(row)
            active_y = b+h
    return labels


def reconcile_intervals(labels, contours, scale):
    unmatched = list(contours)
    combined = []
    tolerance = max(.5, (scale or 0)*6)
    for row in labels:
        top, bottom = row["top_depth_m"], row["bottom_depth_m"]
        nearby = [v for v in unmatched if v["top_depth_m"] <= bottom+tolerance and v["bottom_depth_m"] >= top-tolerance]
        contour = min(nearby, key=lambda v: abs(v["top_depth_m"]+v["bottom_depth_m"]-top-bottom), default=None)
        row = dict(row, category=None, source="Подпись под стволом")
        if contour:
            unmatched.remove(contour)
            category = contour["category"]
            row.update(contour_category=category, contour_top_m=contour["top_depth_m"], contour_bottom_m=contour["bottom_depth_m"],
                       source="Подпись под стволом и цветной контур")
            grade_category = ">=0.01" if row["grade_percent"]>=.01 else "<0.01"
            if category != grade_category:
                row["review_issue"] = "Цвет контура и содержание в подписи требуют сверки"
            else:
                row["category"] = category
        else:
            row["review_issue"] = "Категория требует проверки контура"
        combined.append(row)
    return sorted(combined + unmatched, key=lambda row: row["top_depth_m"])

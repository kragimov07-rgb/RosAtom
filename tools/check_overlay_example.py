"""Проверка обычной выгрузки 17363/18 по заранее прочитанным участкам чертежа."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "6fc983405db4d91af9d813815a6dde1f739c5aa709792b342103315f05eeabc7"
BRECCIA = "Зона дробления и брекчирования"
CATACLASIS = "Зона катаклаза"
YELLOW = "Окисленные, лимонитизированные"
PINK = "Окисленные, гидрогематитизированные"
TYPES = {"tectonic":"Тектоническое нарушение","geochemical":"Геохимический тип осадков"}
STEMS = {"7790":(495,646),"906":(2400,810),"900":(989,650)}


def sheet_records(sheet):
    rows = sheet.values
    header = next(rows)
    return [dict(zip(header, row, strict=True)) for row in rows]


def rgb_close(observed, expected):
    if not isinstance(observed, str) or not observed.startswith("#") or len(observed) != 7:
        return False
    a = bytes.fromhex(observed[1:])
    b = bytes.fromhex(expected[1:])
    return max(abs(x-y) for x,y in zip(a,b,strict=True)) <= 8


def check(project_path):
    p = json.loads(project_path.read_text(encoding="utf-8-sig"))
    errors = []
    def expect(ok, message):
        if not ok:
            errors.append(message)

    source = (project_path.parent / p["image"]).resolve()
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    expect(digest == SOURCE_SHA256 and p.get("pdf_page") == 18
           and p["image_size_px"] == [4500,1968] and p.get("legend")=="appendix17",
           "Проверка рассчитана на исходную страницу 18 файла 17363.pdf шириной 4500 px и легенду 17")

    json_rows = Counter()
    findings = {}
    axes = {}
    for profile in p["profiles"]:
        for w in profile["wells"]:
            number = str(w["number"])
            rows = w.get("overlays")
            expect(isinstance(rows,list),f"{number}: интервалы не обработаны")
            (mx,my),(bx,by) = w["mouth_px"],w["bottom_px"]
            for expected,(x,y) in STEMS.items():
                if my <= y < by and abs(mx+(y-my)*(bx-mx)/(by-my)-x) <= 8:
                    expect(expected not in axes,f"{expected}: два ствола на месте одного ручного маркера")
                    axes[expected] = (profile["name"],number)
                    findings[expected] = rows or []
            for r in rows or []:
                status = ("Требуется сверка" if r.get("review",True) else
                          "Проверено пользователем" if r.get("manual") else "Автоматическая интерпретация")
                json_rows[(profile["name"],number,TYPES[r["kind"]],r["name"],r["top_y_px"],r["bottom_y_px"],
                           r["source"],status,r.get("color_hex"),r.get("legend_color_hex"))] += 1
    for number in ("7790","906","900"):
        expect(number in axes,f"{number}: пропущен ствол у координат {STEMS[number]}")
        if number in axes and axes[number][1] != number:
            print(f"Ошибка OCR номера: на чертеже {number}, в JSON и выгрузке {axes[number][1]}. "
                  f"Интервалы сверяются у фактической оси x={STEMS[number][0]} px.")

    # Ручная оценка пересечения прерывистых бортов допускает до 10 px на каждом
    # конце. На переходе фоновой заливки допуск 5 px. Высоты листа здесь не проверяются.
    cases = [("7790","tectonic",BRECCIA,616,708,10,None),
             ("906","tectonic",CATACLASIS,779,841,10,None),
             ("7790","geochemical",YELLOW,375,411,5,"#FFFCC7")]
    for number,kind,name,top,bottom,tolerance,color in cases:
        matched = [r for r in findings.get(number,[]) if r["kind"]==kind and r["name"]==name
                   and abs(r["top_y_px"]-top)<=tolerance and abs(r["bottom_y_px"]-bottom)<=tolerance]
        expect(len(matched)==1,f"{number}: нужен один «{name}» {top}–{bottom} px, допуск ±{tolerance} px")
        if matched and color:
            expect(rgb_close(matched[0].get("color_hex"),color) and matched[0].get("legend_color_hex")==color,
                   f"{number}: цвет охарактеризованной по легенде жёлтой полосы")
    covers = [r for r in findings.get("7790",[]) if r["top_y_px"] <= 646 < r["bottom_y_px"]]
    expect(any(r["kind"]=="tectonic" and r["name"]==BRECCIA for r in covers)
           and any(r["kind"]=="geochemical" and r["name"]==PINK and rgb_close(r.get("color_hex"),"#FFF0F7")
                   and r.get("legend_color_hex")=="#FFF0F7" for r in covers),
           "7790: на y=646 px одновременно видны пояс дробления и розовый гидрогематитизированный фон")
    expect(not any(r["kind"]=="tectonic" for r in findings.get("900",[])),
           "900: тектонического пояса у ствола не видно")

    book = load_workbook(project_path.with_suffix(".xlsx"),read_only=True,data_only=True)
    try:
        rows = sheet_records(book["Наложенные интервалы"])
        xlsx_rows = Counter((r["Профиль"],str(r["Скважина"]),r["Тип"],r["Название по легенде"],
                             r["Кровля Y, px"],r["Подошва Y, px"],r["Источник"],r["Статус"],
                             r["Цвет на рисунке, RGB"],r["Цвет в легенде, RGB"]) for r in rows)
        expect(xlsx_rows==json_rows,"Набор интервалов, отметок Y, источников, статусов или RGB различается в JSON и XLSX")
        layers = [r for r in sheet_records(book["Слои"]) if
                  (r["Профиль"],str(r["Скважина"]))==axes.get("7790") and r["Y, px"]>=646]
        if layers:
            host = min(layers,key=lambda r:r["Y, px"])
            expect(bool(host["Литология"]) and host["Литология"] not in (BRECCIA,PINK)
                   and BRECCIA in (host["Тектонические нарушения"] or "").splitlines()
                   and PINK in (host["Геохимические типы осадков"] or "").splitlines(),
                   "7790: в строке вмещающего слоя должны быть и литология, и оба наложенных обозначения")
        else:
            errors.append("7790: в Excel нет вмещающего слоя для y=646 px")
    finally:
        book.close()
    for number in ("7790","906","900"):
        print(number,[(r["name"],r["top_y_px"],r["bottom_y_px"],r.get("color_hex"))
                      for r in findings.get(number,[])])
    print(f"Всего наложенных интервалов, JSON / Excel: {sum(json_rows.values())} / {sum(xlsx_rows.values())}")
    return errors


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",nargs="?",type=Path,default=ROOT/"work/overlay_review/17363_p18.json")
    errors = check(parser.parse_args().project.resolve())
    if errors:
        raise SystemExit("\n".join(errors))
    print("Контрольные участки и строки выгрузки прошли проверку.")

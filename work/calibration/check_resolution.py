"""Проверка калибровки на той же странице после изменения разрешения растра."""

import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import cv2
from rapidocr_onnxruntime import RapidOCR
from section_calibration import apply_profile_calibration, vertical_scale
from section_source import read_sheet

cv2.setNumThreads(2)
engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
project = json.loads((ROOT/"deliverables/validation/17905_p11.json").read_text(encoding="utf-8"))
original = read_sheet(ROOT/"17905.pdf",11,3909)
results = []
for ratio in (1, 0.75, 0.5):
    profile = deepcopy(project["profiles"][0])
    image = cv2.resize(original, None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    wells = profile["wells"]
    for well in wells:
        for key in ("mouth_px","bottom_px"):
            well[key] = [round(v*ratio) for v in well[key]]
    apply_profile_calibration(wells, image, engine, [round(v*ratio) for v in profile["bounds_px"]])
    target = wells[1]
    scale = vertical_scale(target)
    elevation = target["elevation_m"] - (547.6*ratio-target["mouth_px"][1])*scale if scale else None
    results.append({"image_ratio":ratio, "scale_m_per_px":scale, "contact_m":elevation, "anchor":target.get("scale_calibration")})
Path(__file__).with_name("resolution.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print([(r["image_ratio"],r["scale_m_per_px"],r["contact_m"]) for r in results])

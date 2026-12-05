"""Проверка устойчивости на фиксированных искажениях реальных контрольных фрагментов."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from train_legend_model import ROOT, SOURCES, field_examples, read_rows
from section_legend_model import patch_class_scores
from section_synthetic_model import synthetic_scores


def scan_copy(patch, seed):
    rng = np.random.default_rng(seed)
    height, width = patch.shape[:2]
    center = ((width - 1) / 2, (height - 1) / 2)
    transform = cv2.getRotationMatrix2D(center, 1.5, 1.12)
    transform[:, 2] += [2., -1.]
    result = cv2.warpAffine(patch, transform, (width, height),
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    result = cv2.GaussianBlur(result, (3, 3), .6)
    noise = rng.normal(0, 3, (height, width, 1)).astype(np.float32)
    result = np.clip(.8 * result + 44 + noise, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, 60])
    if not ok:
        raise ValueError("Не удалось воспроизвести JPEG-сжатие фрагмента.")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def with_lines(patch):
    result = patch.copy()
    height, width = result.shape[:2]
    cv2.line(result, (width//3, 0), (width//3 + 1, height-1), (64, 64, 64), 1, cv2.LINE_AA)
    cv2.line(result, (0, 3*height//4), (width-1, height//2), (156, 80, 35), 1, cv2.LINE_AA)
    return result


def check(output):
    manifest = json.loads((ROOT / "validation/new_geology_sources.json").read_text(encoding="utf-8"))
    keys = {source: key for key, source in SOURCES.items()}
    fields = [r for f in ("folder3_regions.csv", "numbered_regions.csv") for r in read_rows(f) if r["split"] == "test"]
    fields += read_rows("new_geology_field_boxes.csv") + read_rows("lithology_extra_regions.csv")
    rows = []
    for patch, ref in field_examples(fields, manifest):
        key = keys[ref["source"]]
        identity = "/".join(str(ref[k]) for k in ("source", "page", "left", "top", "right", "bottom"))
        seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], "little")
        for variant, image in (("original", patch), ("scan", scan_copy(patch, seed)), ("lines", with_lines(patch))):
            names, raw = patch_class_scores([image], key)
            new_votes = synthetic_scores(image, key)
            votes = {}
            if raw is not None:
                # Для обеих моделей одна температура, вклад каждой фиксирован до проверки.
                old_votes = np.exp((raw - raw.max()) / .15)
                votes = dict(zip(names.tolist(), (old_votes / old_votes.sum()).tolist()))
            joint_votes = {name: .5 * (votes.get(name, 0.) + new_votes.get(name, 0.))
                           for name in sorted(votes.keys() | new_votes.keys())}
            rows.append({"region": identity, "variant": variant, "reference": ref["lithology"],
                         "model": max(votes, key=votes.get, default=None),
                         "synthetic": max(new_votes, key=new_votes.get, default=None),
                         "ensemble": max(joint_votes, key=joint_votes.get, default=None)})
    metrics = {}
    for variant in ("original", "scan", "lines"):
        subset = [r for r in rows if r["variant"] == variant]
        metrics[variant] = {m: sum(r[m] == r["reference"] for r in subset) for m in ("model", "synthetic", "ensemble")}
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps({"regions": len(fields), "metrics": metrics, "rows": rows},
                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "work/synthetic_rocks/noise.json")
    cv2.setNumThreads(2)
    check(parser.parse_args().output)

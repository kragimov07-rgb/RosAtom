"""Reproduce the 10-page comparison without a legend page, PDF name or printed legend reference."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from axcore.pdf import open_archive
from section_legend_catalog import select_fallback_legend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["development", "additional"])
    args = parser.parse_args()
    fixture = json.loads((ROOT / "validation/blind_catalog_geometry.json").read_text(encoding="utf-8"))
    hits = [0, 0]
    pages = 0
    for case in fixture:
        if args.group and case["group"] != args.group:
            continue
        image = open_archive(ROOT / case["source"]).page_image(case["page"] - 1, case["max_dim"])
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        # No OCR engine and no source, page title, well number, or expected label passed to the selector.
        result = select_fallback_legend(image, case["profiles"])
        hatch = result.get("color_evidence", {}).get("hatch_legend", result["legend"])
        target = case["expected"]
        hits[0] += hatch == target
        hits[1] += result["legend"] == target
        pages += 1
        print(case["source"], case["page"], "expected", target, "hatches", hatch,
              "with palette", result["legend"], result["confidence"], flush=True)
    print(f"Hatches {hits[0]}/{pages}; hatches with palette {hits[1]}/{pages}.")


if __name__ == "__main__":
    main()

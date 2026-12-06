"""Подготовить образцы тектоники и оруденения для автономной легенды."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from axcore.pdf import open_archive


def main():
    folder = ROOT / "legend"
    records = json.loads((folder / "section_symbols.json").read_text(encoding="utf-8"))
    atlas = {}
    for key, record in records.items():
        archive = open_archive(ROOT / record["file"])
        image = archive.page_image(record["page"] - 1, 4500)
        # Координаты прямоугольников в JSON сняты при ширине исходного листа 1280 px.
        scale = image.width / 1280
        for group in ("tectonics", "ore"):
            tiles = []
            for box, _ in record[group]:
                crop = image.crop(tuple(round(value * scale) for value in box))
                tile = ImageOps.pad(crop, (192, 88), method=Image.Resampling.LANCZOS, color="white")
                tiles.append(np.asarray(tile))
            atlas[f"{key}_{group}"] = np.stack(tiles)
    np.savez_compressed(folder / "section_symbols.npz", **atlas)


if __name__ == "__main__":
    main()

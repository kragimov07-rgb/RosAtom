"""Rebuild the read-only SQLite swatch catalog from the printed legends in the project."""

import argparse
import json
import sqlite3
import sys
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from section_legend_model import SOURCES, legend_swatches
from section_synthetic_model import synthetic_model, texture_descriptor


def _insert_symbols(db):
    """Keep overlays separate from the rock swatches used for ranking."""
    data = ROOT / "legend"
    records = json.loads((data / "section_symbols.json").read_text(encoding="utf-8"))
    palettes = json.loads((data / "geochemical_colors.json").read_text(encoding="utf-8"))

    def store(key, group, n, label, file, page, width, box, sample_kind, image):
        success, png = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not success:
            raise ValueError(f"Cannot encode legend symbol {key} {group} {n}")
        db.execute("INSERT INTO symbols VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (key, group, n, label, file, page, width, json.dumps(box), sample_kind, png.tobytes()))

    with np.load(data / "section_symbols.npz", allow_pickle=False) as atlas:
        for key, record in records.items():
            for group in ("ore", "tectonics"):
                samples = atlas[f"{key}_{group}"]
                for n, ((box, label), image) in enumerate(zip(record[group], samples, strict=True), 1):
                    store(key, group, n, label, record["file"], record["page"], 1280, box, "printed_crop", image)
    for key, palette in palettes.items():
        for n, sample in enumerate(palette["swatches"], 1):
            image = np.full((16, 16, 3), sample["rgb"], dtype=np.uint8)
            store(key, "geochemistry", n, sample["name"], palette["archive"], palette["page"],
                  palette["reference_width_px"], sample["sample_box_px"], "sampled_rgb", image)


def build(output):
    sources = json.loads((ROOT / "validation/new_geology_sources.json").read_text(encoding="utf-8"))
    vocabulary = synthetic_model()["vocabulary"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        # A sibling file inherits the workspace ACL. A file in a temporary directory
        # can retain that directory's private Windows ACL after an atomic rename.
        target = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
        target.touch(exist_ok=False)
        cleanup.callback(target.unlink, missing_ok=True)
        db = sqlite3.connect(target)
        try:
            db.executescript("""
                PRAGMA foreign_keys=ON;
                CREATE TABLE legends (
                    id TEXT PRIMARY KEY, appendix INTEGER NOT NULL UNIQUE,
                    source TEXT NOT NULL, page INTEGER NOT NULL);
                CREATE TABLE swatches (
                    legend_id TEXT NOT NULL REFERENCES legends(id), ordinal INTEGER NOT NULL,
                    lithology TEXT NOT NULL, png BLOB NOT NULL, texture_f32le BLOB,
                    PRIMARY KEY (legend_id, ordinal));
                CREATE TABLE symbols (
                    legend_id TEXT NOT NULL REFERENCES legends(id),
                    kind TEXT NOT NULL CHECK(kind IN ('ore','tectonics','geochemistry')),
                    ordinal INTEGER NOT NULL, label TEXT NOT NULL, source TEXT NOT NULL,
                    page INTEGER NOT NULL, reference_width_px INTEGER NOT NULL,
                    source_box_px TEXT NOT NULL, sample_kind TEXT NOT NULL, png BLOB NOT NULL,
                    PRIMARY KEY (legend_id,kind,ordinal));
                PRAGMA user_version=2;
            """)
            for key in sorted(["appendix10", *SOURCES], key=lambda k: int(k[8:])):
                if key == "appendix10":
                    source, page = "полная 1 папка .pdf", 9
                else:
                    info = sources[SOURCES[key]]
                    source, page = info["filenames"][0], info["legend_page"]
                db.execute("INSERT INTO legends VALUES (?,?,?,?)", (key, int(key[8:]), source, page))
                names, images = legend_swatches(key)
                for ordinal, (name, image) in enumerate(zip(names, images, strict=True), 1):
                    success, png = cv2.imencode(".png", image)
                    if not success:
                        raise ValueError(f"Не удалось сохранить образец {key} №{ordinal}")
                    vector = texture_descriptor(image, vocabulary)
                    db.execute("INSERT INTO swatches VALUES (?,?,?,?,?)",
                               (key, ordinal, str(name), png.tobytes(),
                                vector.astype("<f4").tobytes() if vector is not None else None))
            _insert_symbols(db)
            db.commit()
        finally:
            db.close()
        target.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "legend/catalog.sqlite3")
    build(parser.parse_args().output)

"""Run the GE2340 colour and edge baseline. Requires Pillow, numpy and openpyxl."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from PIL import Image, ImageOps


def features(path):
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.int32)
    h, s, v = hsv.transpose(2, 0, 1)
    colour = np.bincount(((h // 32) * 16 + (s // 64) * 4 + v // 64).ravel(), minlength=128)
    dy, dx = np.gradient(np.asarray(rgb.convert("L"), dtype=float))
    magnitude = np.hypot(dx, dy)
    angle = (np.arctan2(dy, dx) % np.pi) * 8 / np.pi
    bins = np.minimum(angle.astype(int), 7)
    edges = np.bincount(bins.ravel(), weights=magnitude.ravel(), minlength=8)
    return colour / colour.sum(), edges / max(edges.sum(), 1e-12)


def similarity(query, item):
    colour = np.minimum(query[0], item[0]).sum()
    edge = np.minimum(query[1], item[1]).sum()
    return 0.5 * colour + 0.5 * edge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    book = load_workbook(args.project / "records.xlsx", read_only=True, data_only=True)
    catalogue = {item: features(args.project / "catalogue" / photo)
                 for item, photo, _ in book["Catalogue"].values if item and item != "Item ID"}
    queries = list(book["Queries"].values)[1:]
    book.close()
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["query", "expected", "top1", "top2", "top3", "top1_score", "correct_item_rank", "search_ms"])
        for photo, _, expected in queries:
            start = time.perf_counter()
            query = features(args.project / "queries" / photo)
            scores = sorted(((similarity(query, item), key) for key, item in catalogue.items()), reverse=True)
            elapsed_ms = (time.perf_counter() - start) * 1000
            ids = [key for _, key in scores]
            rank = "" if expected == "NONE" else ids.index(expected) + 1
            writer.writerow([photo, expected, *ids[:3], round(scores[0][0], 4), rank, round(elapsed_ms, 2)])


if __name__ == "__main__":
    main()

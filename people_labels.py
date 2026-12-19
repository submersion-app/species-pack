#!/usr/bin/env python3
"""The label files for judged diver boxes: one row per candidate box the
diver detector marks, labelled by eye, and one count per image of the
people no box covers.

    people_labels.py --check LABELS MISSES

validates both files and prints their totals. Standard library only, so its
test runs in CI without the model tooling.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import boxes  # noqa: E402

# diver: a person in view, in or out of the water, on that person's
# highest-scoring box. duplicate: any other box on a person already boxed.
# gear: diving equipment with no person in the box (a rope or line, a bag
# or buoy, a reel, a fin or tank alone), kept apart so the report can say
# how often the bar leaves marks on gear. other: anything else (a fish, a
# rock, a reflection).
LABELS = ("diver", "duplicate", "gear", "other")
LABEL_FIELDS = ("image", "box", "x", "y", "w", "h", "score", "label")
MISS_FIELDS = ("image", "misses")


def _rect(box):
    """(x, y, w, h) of a box as the vision tool writes it (width and height)
    or as the label files do (w and h)."""
    return (box["x"], box["y"], box.get("w", box.get("width")), box.get("h", box.get("height")))


def blank_rows(results):
    """One unlabelled row per diver box in each vision tool result, numbered
    best score first. Results with an error, or with no boxes, give none."""
    rows = []
    for result in results:
        if "error" in result:
            continue
        image = os.path.basename(result["path"])
        ranked = sorted(result.get("people") or [], key=lambda b: -b["score"])
        for i, box in enumerate(ranked):
            x, y, w, h = _rect(box)
            rows.append({"image": image, "box": i, "x": x, "y": y, "w": w, "h": h, "score": box["score"], "label": ""})
    return rows


def write_rows(path, rows, fields=LABEL_FIELDS):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".partial", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(path + ".partial", path)


def read_labels(path):
    """The labelled rows by image, numbers as numbers. ValueError on an empty
    or unknown label, a row with no image, or the same box twice."""
    by_image, seen = {}, set()
    with open(path, newline="", encoding="utf-8") as fh:
        for n, row in enumerate(csv.DictReader(fh), start=2):
            image = (row.get("image") or "").strip()
            if not image:
                raise ValueError(f"{path}:{n}: no image")
            if row.get("label") not in LABELS:
                raise ValueError(f"{path}:{n}: label {row.get('label')!r} is not one of {LABELS}")
            key = (image, int(row["box"]))
            if key in seen:
                raise ValueError(f"{path}:{n}: box {key[1]} of {image} appears twice")
            seen.add(key)
            by_image.setdefault(image, []).append(
                {
                    "image": image,
                    "box": key[1],
                    **{k: float(row[k]) for k in ("x", "y", "w", "h", "score")},
                    "label": row["label"],
                }
            )
    return by_image


def read_misses(path):
    """People no box covers, by image. ValueError on a row with no image, a
    count below zero, or the same image twice."""
    misses = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for n, row in enumerate(csv.DictReader(fh), start=2):
            image = (row.get("image") or "").strip()
            if not image:
                raise ValueError(f"{path}:{n}: no image")
            if image in misses:
                raise ValueError(f"{path}:{n}: {image} appears twice")
            count = int(row["misses"])
            if count < 0:
                raise ValueError(f"{path}:{n}: misses below zero")
            misses[image] = count
    return misses


def carry(labelled, new_boxes, min_iou=0.7):
    """`new_boxes` (one image's, from another run), each with the label of
    the labelled box it overlaps most at `min_iou` or more, else an empty
    label to judge by eye."""
    out = []
    for box in new_boxes:
        rect = _rect(box)
        best, best_iou = "", min_iou
        for row in labelled:
            overlap = boxes.iou(rect, _rect(row))
            if overlap >= best_iou:
                best, best_iou = row["label"], overlap
        out.append({**box, "label": best})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", nargs=2, metavar=("LABELS", "MISSES"), required=True)
    args = parser.parse_args(argv)
    try:
        labels = read_labels(args.check[0])
        misses = read_misses(args.check[1])
    except ValueError as e:
        print(e)
        return 1
    rows = [r for rs in labels.values() for r in rs]
    totals = {label: sum(r["label"] == label for r in rows) for label in LABELS}
    print(f"{len(rows)} boxes on {len(labels)} images: {totals}; {sum(misses.values())} people missed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

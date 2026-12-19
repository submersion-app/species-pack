#!/usr/bin/env python3
"""Checks that the two engines find the same divers. Every input is drawn
once at the model's input size (so neither engine resizes anything), the
ONNX model is run in Python as a reference read the way the app reads it
(`readPeople`), and the Core ML (Swift) and ONNX (Dart) engines' boxes are
compared with it and with each other, matched at an IoU of 0.9.

    people_engines.py predraw --size S --out DIR < paths
    people_engines.py reference --model M --block BLOCK.json --out OUT.jsonl < pngs
    people_engines.py compare A.jsonl B.jsonl [--threshold T]

`read_people` and `compare` need only numpy; predrawing needs Pillow and
the reference ONNX Runtime.
"""

import argparse
import json
import os
import sys
from collections import namedtuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import boxes  # noqa: E402

Comparison = namedtuple("Comparison", "boxes photos_differing max_score_diff edge_boxes differing")

# A box this close to the score threshold may fall either side of it in
# two engines' arithmetic; it is counted apart, not as a difference.
EDGE = 0.03


def read_people(boxes_out, logits_out, block):
    """One image's diver boxes from the model's outputs (boxes `[1, Q, 4]`
    as cx, cy, w, h from 0 to 1; logits `[1, Q, classes]`), read as the app
    reads them: the sigmoid of the person class, the score threshold,
    corners clamped to the image (a box with no area left dropped), then
    suppression best first and the cap."""
    import numpy as np

    rects = np.asarray(boxes_out, dtype=np.float64).reshape(-1, 4)
    logits = np.asarray(logits_out, dtype=np.float64)
    logits = logits.reshape(-1, logits.shape[-1])[:, block["classIndex"]]
    scores = (1 / (1 + np.exp(-logits))).astype(np.float32)
    found = []
    for (cx, cy, w, h), s in zip(rects, scores):
        if not s >= block["scoreThreshold"]:
            continue
        x0, y0 = min(max(cx - w / 2, 0.0), 1.0), min(max(cy - h / 2, 0.0), 1.0)
        x1, y1 = min(max(cx + w / 2, 0.0), 1.0), min(max(cy + h / 2, 0.0), 1.0)
        if x1 > x0 and y1 > y0:
            found.append({"x": float(x0), "y": float(y0), "w": float(x1 - x0), "h": float(y1 - y0), "score": float(s)})
    return boxes.merge([found], iou_threshold=block["suppressIoU"], max_boxes=block["maxBoxes"])


def predraw(paths, size, out_dir):
    """Each image converted to sRGB (when it carries a colour profile), drawn
    at `size` square with Pillow's bicubic filter, saved as PNG."""
    import io

    from PIL import Image, ImageCms

    os.makedirs(out_dir, exist_ok=True)
    srgb = ImageCms.createProfile("sRGB")
    out = []
    for path in paths:
        image = Image.open(path)
        profile = image.info.get("icc_profile")
        if profile:
            # The profile describes the pixels as stored (a CMYK or grey
            # photo carries a CMYK or grey profile), so it is applied before
            # any conversion. One that does not fit the image is ignored and
            # the pixels are taken as sRGB: both engines get the same PNG.
            mode = image.mode if image.mode in ("RGB", "CMYK", "L") else "RGB"
            try:
                source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
                image = ImageCms.profileToProfile(image.convert(mode), source, srgb, outputMode="RGB")
            except (ImageCms.PyCMSError, OSError):
                pass
        image = image.convert("RGB").resize((size, size), Image.BICUBIC)
        target = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + ".png")
        image.save(target)
        out.append(target)
    return out


def reference(model_path, pngs, block):
    """The ONNX model run by ONNX Runtime on each pre-drawn PNG, read by
    `read_people`, by file name."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    mean = np.array(block["mean"], dtype=np.float32)
    std = np.array(block["std"], dtype=np.float32)
    found = {}
    for path in pngs:
        x = ((np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255 - mean) / std).transpose(2, 0, 1)[None]
        outputs = session.run(None, {name: x.astype(np.float32)})
        boxes_out = next(o for o in outputs if o.shape[-1] == 4)
        logits_out = next(o for o in outputs if o.shape[-1] != 4)
        found[os.path.basename(path)] = read_people(boxes_out, logits_out, block)
    return found


def _rect(b):
    return (b["x"], b["y"], b.get("w", b.get("width")), b.get("h", b.get("height")))


def compare(a, b, min_iou=0.9, threshold=None):
    """Two engines' boxes by photo, matched best score first at `min_iou`.
    A photo differs when a box has no match, unless that box's score is
    within EDGE of `threshold`; a photo only one side read differs, and so
    does one either side failed on (None), even when both did."""
    total, worst, edge, differing = 0, 0.0, 0, []
    for photo in sorted(set(a) | set(b)):
        if photo not in a or photo not in b:
            differing.append((photo, "read by one side only"))
            continue
        if a[photo] is None or b[photo] is None:
            differing.append((photo, "failed"))
            continue
        left, right = list(a[photo]), list(b[photo])
        total += len(left)
        unmatched = []
        for x in sorted(left, key=lambda box: -box["score"]):
            close = [y for y in right if boxes.iou(_rect(x), _rect(y)) >= min_iou]
            best = min(close, key=lambda y: abs(x["score"] - y["score"]), default=None)
            if best is None:
                unmatched.append(x["score"])
            else:
                worst = max(worst, abs(x["score"] - best["score"]))
                right.remove(best)
        unmatched += [y["score"] for y in right]
        near = [s for s in unmatched if threshold is not None and abs(s - threshold) < EDGE]
        edge += len(near)
        rest = [round(s, 3) for s in unmatched if s not in near]
        if rest:
            differing.append((photo, rest))
    return Comparison(total, len(differing), worst, edge, differing)


def _read(path):
    found = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                # A failed or unread image is not "nobody here": it is kept
                # as None, which compare() counts as differing.
                failed = "error" in r or "peopleFailure" in r or "people" not in r
                found[os.path.basename(r.get("path") or r.get("file"))] = None if failed else (r["people"] or [])
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predraw")
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--out", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--model", required=True)
    r.add_argument("--block", required=True)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--threshold", type=float)
    args = parser.parse_args(argv)
    if args.command == "predraw":
        for path in predraw([line.strip() for line in sys.stdin if line.strip()], args.size, args.out):
            print(path)
    elif args.command == "reference":
        with open(args.block, encoding="utf-8") as fh:
            block = json.load(fh)
        found = reference(args.model, [line.strip() for line in sys.stdin if line.strip()], block)
        with open(args.out, "w", encoding="utf-8") as fh:
            for name, people in found.items():
                fh.write(json.dumps({"path": name, "people": people}) + "\n")
    else:
        result = compare(_read(args.a), _read(args.b), threshold=args.threshold)
        print(
            f"{result.boxes} boxes, {result.photos_differing} photos differing, "
            f"largest score difference {result.max_score_diff:.4f}, {result.edge_boxes} boxes on the threshold's edge"
        )
        for photo, why in result.differing[:10]:
            print("   ", photo, why)
        return 1 if result.photos_differing else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

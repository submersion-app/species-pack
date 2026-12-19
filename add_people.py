#!/usr/bin/env python3
"""Adds the diver detector to the published pack (submersion issue #5887).

Writes the diver model for each engine, zipped as the app unpacks it, and a
manifest that is the published one plus the `peopleDetector` block, the two
model files and the model's credit. It refuses any manifest but the
published base it was measured against, so the numbers in the block are
never put on another pack.

    python3.14 add_people.py --manifest published.json \\
        --models build/people_work/models/384 --block block.json --out out/
"""

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import manifest as pack_manifest  # noqa: E402

BASE_VERSION = "2026.11.20.0513"
# The SHA-256 of that release's manifest.json asset (with names.json).
BASE_MANIFEST_SHA256 = "a79d095bf87fcbc8299dc3be56150fe50eaa089243e6fc69fd4787c3ebf0d57e"

CREDIT = {
    "name": "RF-DETR Nano (COCO)",
    "licence": "Apache-2.0",
    "text": "Roboflow. The published general-purpose weights, trained on COCO; only the person class is used, to find divers.",
}

# Keys the app reads from the block (species_pack_manifest_people.dart).
BLOCK_KEYS = ("id", "format", "file", "inputSize", "mean", "std", "scoreThreshold", "maxBoxes", "classIndex", "suppressIoU")


def _sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def build(published, block, models_dir, out):
    """Writes the diver model's two zips and the manifest with them into
    `out`, returning the zips' paths. The block is checked before anything
    is written, so one the app would refuse leaves `out` as it was. Raises
    ValueError."""
    pack_manifest.check_people(published, block)
    import models
    import onnx_models

    package = os.path.join(models_dir, "detector-people.mlpackage")
    onnx_model = os.path.join(models_dir, "detector-people_onnx", onnx_models.MODEL_NAME)
    for path in (package, onnx_model):
        if not os.path.exists(path):
            raise ValueError(f"no model at {path}")
    os.makedirs(out, exist_ok=True)
    stem = block["file"]
    core_zip = models.zip_model(package, os.path.join(out, pack_manifest.model_zip(stem, "coreml")))
    onnx_zip = onnx_models.zip_onnx(onnx_model, os.path.join(out, pack_manifest.model_zip(stem, "onnx")))
    manifest = pack_manifest.add_people(
        published,
        block,
        [pack_manifest.file_entry(core_zip, "coreml"), pack_manifest.file_entry(onnx_zip, "onnx")],
        CREDIT,
    )
    pack_manifest.write_manifest(os.path.join(out, "manifest.json"), manifest)
    return core_zip, onnx_zip


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", required=True, help=f"the published manifest.json of {BASE_VERSION}")
    parser.add_argument("--models", required=True, help="the folder people_models.py wrote for the chosen size")
    parser.add_argument("--block", required=True, help="the peopleDetector block, as JSON")
    parser.add_argument("--out", required=True, help="where the two zips and manifest.json are written")
    args = parser.parse_args(argv)
    with open(args.block, encoding="utf-8") as fh:
        block = json.load(fh)
    # people_models.py writes each size's models to a folder named for it;
    # a block for one size on another size's model fails every image.
    if os.path.basename(os.path.normpath(args.models)) != str(block.get("inputSize")):
        print(f"error: {args.models} is not the models for inputSize {block.get('inputSize')}", file=sys.stderr)
        return 1
    if _sha256(args.manifest) != BASE_MANIFEST_SHA256:
        print(f"error: {args.manifest} is not the published {BASE_VERSION} manifest", file=sys.stderr)
        return 1
    with open(args.manifest, encoding="utf-8") as fh:
        published = json.load(fh)
    missing = [k for k in BLOCK_KEYS if k not in block]
    if missing:
        print(f"error: the block lacks {missing}", file=sys.stderr)
        return 1
    try:
        core_zip, onnx_zip = build(published, block, args.models, args.out)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for path in (core_zip, onnx_zip):
        print(f"wrote {path}: {os.path.getsize(path) / 1e6:.1f} MB")
    print(f"wrote {os.path.join(args.out, 'manifest.json')} with peopleDetector {block['id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

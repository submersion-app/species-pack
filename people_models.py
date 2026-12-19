#!/usr/bin/env python3
"""The diver detector: the general-purpose RF-DETR Nano, trained on COCO,
fetched at a pinned digest and converted for the app's two engines (Core ML
with 16-bit weights, and ONNX with 16-bit weights). Only its person class is
read. Each conversion is checked against the original on a pinned Commons
photo of one diver, with the fish detector's limits.

    people_models.py --work build/people_work --size 384

writes `<work>/models/<size>/detector-people.mlpackage` and
`<work>/models/<size>/detector-people_onnx/model.onnx`. Needs
requirements.txt."""

import argparse
import os
import shutil
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import models  # noqa: E402

CHECKPOINT_URL = "https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth"
CHECKPOINT_SHA256 = "d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d"

# The person class among the checkpoint's 91 COCO outputs.
PERSON_CLASS = 1

# One diver with a scooter, clearly in view: Diego Delso, "Submarinista con
# propulsor, isla de Corbera, Santander, Espana, 2019-08-15, DD 71",
# Wikimedia Commons, CC BY-SA 4.0. Used only to check conversions, never
# shipped.
CHECK_PHOTO_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/6/6e/"
    "Submarinista_con_propulsor%2C_isla_de_Corbera%2C_Santander%2C_Espa%C3%B1a%2C_2019-08-15%2C_DD_71.jpg"
)
CHECK_PHOTO_SHA256 = "f86e6e5d730a32d8ef292e042955d239af2c0bd9a3d324c04778cd94e698c063"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# The fish detector's limits (models._compare_detector).
MAX_DRIFT = 0.05
MIN_OVERLAP = 0.9
# The original must find the diver at least this surely for the comparison
# to be of a detection, not noise. Lower than the fish detector's 0.5: the
# person class at 576 px scores the check photo's diver 0.48.
MIN_REFERENCE_SCORE = 0.3


def _fetch(url, path, sha256):
    if not os.path.exists(path) or models._sha256(path) != sha256:
        request = urllib.request.Request(url, headers={"User-Agent": models.USER_AGENT})
        with urllib.request.urlopen(request, timeout=600) as response, open(path, "wb") as out:
            shutil.copyfileobj(response, out)
    if models._sha256(path) != sha256:
        raise SystemExit(f"{os.path.basename(path)} does not match its pinned digest")
    return path


def fetch_checkpoint(work):
    """The checkpoint at `<work>/people.pth`, checked against its pin and
    loaded once with only tensors and plain data allowed."""
    os.makedirs(work, exist_ok=True)
    path = _fetch(CHECKPOINT_URL, os.path.join(work, "people.pth"), CHECKPOINT_SHA256)
    import torch

    # The published checkpoint stores its training arguments as a Namespace.
    with torch.serialization.safe_globals([argparse.Namespace]):
        torch.load(path, map_location="cpu", weights_only=True)
    return path


def fetch_check_photo(work):
    os.makedirs(work, exist_ok=True)
    return _fetch(CHECK_PHOTO_URL, os.path.join(work, "check-diver.jpg"), CHECK_PHOTO_SHA256)


def person_scores(logits, class_index):
    """The sigmoid of one class's logit for each query, from logits shaped
    `[..., queries, classes]`; not the best class, which on a diver may be
    another COCO class."""
    import numpy as np

    flat = np.asarray(logits, dtype=np.float64)
    flat = flat.reshape(-1, flat.shape[-1])[:, class_index]
    return 1 / (1 + np.exp(-flat))


def compare_person(reference_scores, reference_box, scores, boxes, size):
    """`(drift, overlap)` between the original's person scores and best
    person box (x0, y0, x1, y1 in pixels of the `size` square) and a
    converted model's person `scores` and `boxes` (cx, cy, w, h, 0 to 1):
    the largest difference among the ten best scores, each sorted (queries
    with near-equal scores may swap between runtimes), and the overlap of
    the two best boxes."""
    import numpy as np

    ref = np.sort(np.asarray(reference_scores, dtype=np.float64))[::-1][:10]
    got = np.sort(np.asarray(scores, dtype=np.float64))[::-1][: len(ref)]
    drift = float(np.abs(got - ref).max())
    cx, cy, w, h = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)[int(np.argmax(scores))] * size
    overlap = models._iou((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), tuple(reference_box))
    return drift, overlap


def has_reference(person_scores_):
    """Whether the original finds a person surely enough to compare with."""
    import numpy as np

    scores = np.asarray(person_scores_, dtype=np.float64)
    return bool(scores.size) and float(scores.max()) >= MIN_REFERENCE_SCORE


def check_person_drift(drift, overlap):
    # Written so NaN, which no comparison passes, fails the check.
    if not (drift <= MAX_DRIFT and overlap >= MIN_OVERLAP):
        raise SystemExit(
            f"converted diver detector differs from the original (score drift {drift:.4f}, box overlap {overlap:.3f})"
        )


def _model(checkpoint, size):
    from rfdetr import RFDETRNano

    return RFDETRNano(pretrain_weights=checkpoint, resolution=size)


def _check(model, outputs_for, photo, size):
    """Runs the original on the check photo drawn at `size` square, and the
    converted model (`outputs_for` takes a float32 `[1, 3, size, size]`
    input) on the same pixels, and compares their person outputs."""
    import numpy as np
    from PIL import Image

    image = Image.open(photo).convert("RGB").resize((size, size), Image.BICUBIC)
    reference = model.predict(image, threshold=0.0)
    is_person = np.asarray(reference.class_id) == PERSON_CLASS
    ref_scores = np.asarray(reference.confidence)[is_person]
    if not has_reference(ref_scores):
        raise SystemExit(f"the original finds no person (class {PERSON_CLASS}) in the check photo; cannot compare")
    ref_box = np.asarray(reference.xyxy)[is_person][int(np.argmax(ref_scores))]

    x = ((np.asarray(image, dtype=np.float32) / 255 - np.array(MEAN)) / np.array(STD)).transpose(2, 0, 1)[None]
    outputs = outputs_for(x.astype(np.float32))
    boxes = next(v for v in outputs if v.shape[-1] == 4).reshape(-1, 4)
    logits = next(v for v in outputs if v.shape[-1] != 4)
    scores = person_scores(logits, PERSON_CLASS)
    drift, overlap = compare_person(ref_scores, ref_box, scores, boxes, size)
    print(f"  person score drift {drift:.4f}, box overlap {overlap:.3f}")
    check_person_drift(drift, overlap)


def convert_coreml(checkpoint, out_dir, size, photo):
    """The detector as a 16-bit Core ML package at
    `<out_dir>/detector-people.mlpackage`, checked against the original."""
    import coremltools as ct
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)
    model = _model(checkpoint, size)
    produced = model.export(output_dir=out_dir, format="coreml", coreml_precision="float16", verbose=False)
    target = os.path.join(out_dir, "detector-people.mlpackage")
    if os.path.exists(target):
        shutil.rmtree(target)
    shutil.move(str(produced), target)
    converted = ct.models.MLModel(target)
    input_name = converted.get_spec().description.input[0].name
    try:
        _check(model, lambda x: [np.asarray(v) for v in converted.predict({input_name: x}).values()], photo, size)
    except BaseException:
        shutil.rmtree(target)
        raise
    return target


def convert_onnx(checkpoint, out_dir, size, photo):
    """The detector as ONNX with 16-bit weights at
    `<out_dir>/detector-people_onnx/model.onnx`, checked against the
    original before it is put in place."""
    import numpy as np
    import onnx

    import onnx_models

    os.makedirs(out_dir, exist_ok=True)
    model = _model(checkpoint, size)
    produced = onnx_models.exported_model(str(model.export(output_dir=out_dir, format="onnx", verbose=False)))
    target_dir = os.path.join(out_dir, "detector-people_onnx")
    os.makedirs(target_dir, exist_ok=True)
    return onnx_models.save_checked(
        onnx_models.weights_to_float16(onnx.load(produced)),
        os.path.join(target_dir, onnx_models.MODEL_NAME),
        lambda path: _check(model, lambda x: [np.asarray(v) for v in onnx_models.run(path, x)], photo, size),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", required=True)
    parser.add_argument("--size", type=int, required=True)
    args = parser.parse_args(argv)
    checkpoint = fetch_checkpoint(args.work)
    photo = fetch_check_photo(args.work)
    out_dir = os.path.join(args.work, "models", str(args.size))
    print("coreml", convert_coreml(checkpoint, out_dir, args.size, photo))
    print("onnx", convert_onnx(checkpoint, out_dir, args.size, photo))
    return 0


if __name__ == "__main__":
    sys.exit(main())

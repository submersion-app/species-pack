# The diver detector

A pack may carry a people detector, which finds divers in photos and
videos. It is the general-purpose RF-DETR Nano trained on COCO (Roboflow,
Apache-2.0), of which only the person class is read. It is an optional
`peopleDetector` block in the manifest, outside the animal detectors: its
id is not part of the detector set, so adding or changing it makes no
device detect animals again.

The measurement behind the published block is
[`testdata/people/report.md`](../testdata/people/report.md); the design is
the app repository's
`docs/design/specs/2026-12-18-divers-in-media-pack-design.md`. What the app
does with the block is in its guide, under "The people detector".

Work goes in `build/people_work` unless `--work` names another folder.
`fetch_people.py` needs `ffmpeg` and `ffprobe` on the path.

## Rerunning the measurement

Convert the model for both engines at the measured input size. Each
conversion is checked against the original on a pinned Commons photo of
one diver:

```bash
.venv/bin/python -I people_models.py --work build/people_work --size 384
```

Fetch the published pack's manifest and Core ML models (the vision tool
runs them beside the diver model), then the test set.

`published`, and `add_people.py` later, accept one manifest only: the
`2026.11.20.0513` manifest as it was before the diver detector was added,
pinned by hash in `add_people.py`. The live manifest has carried the
detector since 2026-12-23, so in a fresh work folder `published` stops
with "is not the published 2026.11.20.0513 manifest". Put the pinned
manifest in the work folder first. It is the live one without the block,
its two model files and its credit, and `published` checks it against the
pin before it fetches the models:

```bash
mkdir -p build/people_work/published && gh release download 2026.11.20.0513 --repo submersion-app/species-pack -p manifest.json -O build/people_work/live-manifest.json
```

```bash
python3.14 -I - build/people_work/live-manifest.json build/people_work/published/manifest.json <<'EOF'
import json, sys
sys.path.insert(0, ".")
import add_people, manifest as mf
m = json.load(open(sys.argv[1], encoding="utf-8"))
stem = m.pop("peopleDetector")["file"]
m["files"] = [f for f in m["files"] if not f["name"].startswith(stem + ".")]
m["credits"] = [c for c in m["credits"] if c != add_people.CREDIT]
mf.write_manifest(sys.argv[2], m)
EOF
```

```bash
.venv/bin/python -I fetch_people.py published --work build/people_work
```

```bash
.venv/bin/python -I fetch_people.py photos --work build/people_work
```

```bash
.venv/bin/python -I fetch_people.py videos --work build/people_work
```

`photos` and `videos` fetch exactly what `testdata/people/public.csv` lists
and leave it as it is. Only without that file do they draw a new set from
Commons and write it. Frames from the maintainer's own videos are a second
set that stays in the work folder (`fetch_people.py own --folder FOLDER`).

Build the vision tool from the app's `VisionPipeline.swift`, then run the
diver model at a low bar to get the candidate boxes:

```bash
SUBMERSION_APP=../submersion vision_cli/build.sh build/people_work/species_vision
```

```bash
.venv/bin/python -I fetch_people.py boxes --size 384 --set public --work build/people_work
```

`boxes` measures only the images `public.csv` credits, less those in
`excluded.csv`. It writes fresh blank label files only when none exist. The
committed labels are matched to boxes by image and box number, so on
another machine compare the boxes one by one before reusing them.

## Labelling

For a new model, input size or test set, the boxes are judged by eye.
`fetch_people.py sheets --size 384 --set public` draws them on contact
sheets. Each candidate box gets a row in the labels file, and each image a
count of the people no box covers in the misses file. Validate both:

```bash
.venv/bin/python -I people_labels.py --check testdata/people/labels-384.csv testdata/people/misses.csv
```

## Choosing the numbers

```bash
.venv/bin/python -I people_score.py --labels testdata/people/labels-384.csv --misses testdata/people/misses.csv --choose
```

Each image's boxes are read as the app reads them (score threshold, then
suppression best first, then the cap) for each suppression overlap and each
score, and counted. The bar is the lowest score at which at least 9 marks
in 10 are real divers. `--report OUT` writes the report;
`testdata/people/block.json` holds the chosen block.

A change to any number in the block is a change to the detector: give it a
new `id`. The app compares the id to decide whether a photo's diver check
is current.

## The engines

Both engines must find the same divers. Every input is drawn once at the
model's input size, so neither engine resizes anything; the ONNX model is
run in Python as a reference, read the way the app's `readPeople` reads
it; and the Core ML (Swift) and ONNX (Dart) engines' boxes are compared
with it and with each other, matched at an IoU of 0.9.

```bash
.venv/bin/python -I fetch_people.py measured --work build/people_work | .venv/bin/python -I people_engines.py predraw --size 384 --out DIR
```

`predraw` reads image paths on standard input and prints the drawn PNGs'
paths. `reference` reads those paths and writes the reference boxes
(`--model M --block testdata/people/block.json --out OUT.jsonl`).

The two engines' runs are made on the same PNGs. The Core ML run is the
vision tool (`vision_cli/build.sh`) with `--people` naming the diver
model, on a manifest that has the `peopleDetector` block. The ONNX run is
the app's scoring runner with `peopleDetector`, the model's path, in its
request. Each writes JSON lines with a `people` list per image.

`compare A.jsonl B.jsonl` prints how many photos differ and the first ten,
and exits 1 when any does. A difference is then judged by eye, as the
report's "The engines" section did: 3 photos of 566 differed, each a pair
of near-equal boxes on one diver.

## Adding it to the pack

```bash
.venv/bin/python -I add_people.py --manifest build/people_work/published/manifest.json --models build/people_work/models/384 --block testdata/people/block.json --out build/people_work/pack
```

It writes the diver model for each engine, zipped as the app unpacks it,
and a manifest that is the published one plus the `peopleDetector` block,
the two model files and the model's credit. It refuses any manifest but
the pinned one (see "Rerunning the measurement" for how to recreate it
now that the live manifest has the block), and it refuses a manifest that
already has a block. Changing the detector on a pack that already carries
one therefore needs a change to `add_people.py` first; that is code to
write and review, not a step here.

Publishing the result is a same-version republish: see
[publish.md](publish.md#the-diver-detector).

## A new pack version

A device that takes a pack version without the block stops finding divers,
so check every new version for it. No new version gets it by itself:

- **`build_pack.py`** writes a manifest with no block.
- **`train_naming.py`** copies every file its base manifest lists and
  derives the new manifest from the base's, so a trained pack has the block
  only if its base has. A base must be an untrained pack
  ([train-naming.md](train-naming.md#the-base-pack)), and neither a fresh
  build nor `2026.11.18.0356` carries it.
- **`add_people.py`** accepts only its pinned manifest (`BASE_VERSION` and
  `BASE_MANIFEST_SHA256`).

To carry the detector over: publish the new pack as a pre-release, point
the two pins at that pre-release's manifest in a pull request, run
`add_people.py` on it with the same models and block, and put the result
in the release before it becomes the latest.

The diver model reads the photo itself, not the animal models' output, so
the measured block is expected to hold on a new pack. Run the engines check
again if the app's vision pipeline changed since the block was measured.

Leaving the detector out of a version is the maintainer's choice, written
in the release notes. The release checklist asks which it is.

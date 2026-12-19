# Diver detector measurement (December 2026)

Slice 2 of submersion issue #5887. The design is the app repository's
`docs/design/specs/2026-12-18-divers-in-media-pack-design.md`; the plan is
`docs/design/plans/2026-12-18-divers-in-media-pack.md` beside it.

## The model

The general-purpose RF-DETR Nano trained on COCO, published by Roboflow under
Apache-2.0 (`people_models.py`, checkpoint pinned by SHA-256), reading only
the person class (index 1 of 91). Credit: "RF-DETR Nano (COCO)". Each
conversion is checked against the original on a pinned Commons photo of one
diver, drawn at the input size:

| Size | Engine | Top-10 person score drift | Best box overlap |
| --- | --- | --- | --- |
| 384 | Core ML, 16-bit | 0.019 | 0.998 |
| 384 | ONNX, 16-bit weights | 0.018 | 0.998 |
| 576 | Core ML, 16-bit | 0.019 | 0.995 |
| 576 | ONNX, 16-bit weights | 0.015 | 0.997 |

## The test set

- 295 openly licensed photos from Commons diver categories and their
  subcategories (1,572 found, 300 drawn), and 300 frames from 32 openly
  licensed Commons diving videos (52 found), a frame every 2 seconds, at most
  10 per video. Each is credited in `public.csv`; `fetch_people.py photos`
  and `videos` fetch them again. Five drawn photos had a CC BY or BY-SA
  licence but no author to credit, so they were taken out of the set.
- 29 more images are left out of the measurement, each with its reason in
  `excluded.csv`: drawings, prints and posters, crowds too small or close to
  tell apart by eye, and one frame caught between two shots. 566 are
  measured.
- 200 frames from 41 of the maintainer's own dive videos, a second check.
  They stay on his machine; only the totals below are recorded.

## Labelling

The detector ran through the vision tool at a score of 0.1, suppression 0.7
and no cap, and every box was labelled by eye on contact sheets, in two
passes (the second over every diver below 0.3 and every other box above 0.3;
it changed 7 labels):

| Set | Boxes | Diver | Duplicate | Gear | Other | People with no box |
| --- | --- | --- | --- | --- | --- | --- |
| Public, 384 px | 2,286 | 681 | 997 | 61 | 547 | 11 |
| Public, 576 px | 2,078 | 673 | 525 | 27 | 853 | 19 |
| Maintainer's frames | 620 | 149 | 306 | 16 | 149 | 5 |

A diver is any person in view, in or out of the water, whole or partly (the
camera holder's own hand counts); a duplicate is any other box on a person
already boxed; gear is equipment with no person in the box (a line, bag,
buoy, reel, a fin or tank alone).

## The numbers

Measured as the app reads the boxes (threshold, then suppression best first,
then the cap) for each `suppressIoU` in 0.5, 0.6 and 0.7 and each score from
0.10 to 0.95. The bar is the lowest score at which at least 90% of marks on
the public set are real; `suppressIoU` is the one finding the most divers
there.

The tighter settings are replayed from the labelling run's boxes, which
were already suppressed at 0.7. In principle a box that removed another at
0.7 can itself be removed at 0.5, bringing the other back, so the replay was
checked against the vision tool run directly at 0.35 with 0.5 and at 0.36
with 0.6: the same boxes, with the same scores, on all 566 images.

| `suppressIoU` | Bar | Marks | Real | Divers found |
| --- | --- | --- | --- | --- |
| 0.5 | 0.35 | 652 | 590 | 590 of 692 |
| 0.6 | 0.36 | 647 | 588 | 588 of 692 |
| 0.7 | 0.36 | 652 | 588 | 588 of 692 |

Chosen: `inputSize` 384, `scoreThreshold` 0.35, `suppressIoU` 0.5,
`maxBoxes` 12, id `rfdetr-nano-coco-person-384-20261218` (`block.json`).
The shares below are counted with that cap applied.

| Part | Marks | Real marks (95% interval) | Divers found (95% interval) |
| --- | --- | --- | --- |
| Public | 652 | 90.5% (88.0% to 92.5%) | 85.3% (82.4% to 87.7%) |
| Photos | 491 | 91.4% (88.6% to 93.6%) | 85.5% (82.3% to 88.3%) |
| Video frames | 161 | 87.6% (81.6% to 91.8%) | 84.4% (78.2% to 89.1%) |

Around the bar, `suppressIoU` 0.5:

| Score | Marks | Real | Found |
| --- | --- | --- | --- |
| 0.30 | 715 | 85.7% | 88.6% |
| 0.32 | 693 | 87.2% | 87.3% |
| 0.34 | 667 | 89.4% | 86.1% |
| 0.35 | 652 | 90.5% | 85.3% |
| 0.36 | 644 | 91.1% | 84.8% |
| 0.38 | 631 | 92.1% | 84.0% |
| 0.40 | 609 | 93.6% | 82.4% |

The most real divers in one public image at the bar is 10, so `maxBoxes`
takes its floor of 12.

**Stray marks and the rope or bag question.** At the bar 62 marks are not
divers: 33 duplicates, 26 other things (fish, statues, rock) and 3 on gear.
Ropes and bags need no filter beyond the bar.

**Images the tool could not read.** None, in the public set or the
maintainer's frames: every image gave a result, and the diver model ran on
each.

## 576 px

The same people were counted at both sizes (everyone either size boxed, plus
the misses). 576 px, at its own bar of 0.35 and `suppressIoU` 0.7, marks 653
with 90.4% real and finds 85.3% of divers, the same as 384: no gain, so 384
stays. The diver model adds about 17 ms per image at 384 and 20 ms at 576
on the Apple M5 Pro that measured it (150 images, wall time with the model
less without).

## The maintainer's frames

At the chosen numbers: 113 marks, 92.9% real (86.6% to 96.4%); 154 divers,
68.2% found (60.5% to 75.0%). That trips the rule that frames from his own
dives find fewer than 3 in 4 divers while the public set finds more, so the
result went to him before the numbers were fixed. No bar keeps 9 marks in
10 real on the public set and finds 3 in 4 on his frames (at 0.25 his frames
find 79.2% while public marks fall to 79.4% real). He kept 0.35. None of his
frames was left out.

## The engines

The measured public images were each drawn once at 384 px square (sRGB, bicubic)
and given to both engines and to an ONNX Runtime reference read as the app's
`readPeople` reads it (`people_engines.py`), at the chosen numbers. Boxes
match at an IoU of 0.9; a box within 0.03 of the bar is counted apart.

| Pair | Boxes | Photos differing | Largest score difference | On the bar's edge |
| --- | --- | --- | --- | --- |
| Reference vs Dart (ONNX) | 662 | 0 | 0.0007 | 0 |
| Reference vs Swift (Core ML) | 662 | 3 | 0.045 | 4 |
| Swift vs Dart | 662 | 3 | 0.045 | 4 |

In each of the 3 photos two of the model's boxes lie on the same diver with
scores within 0.04 of each other; Core ML's 16-bit arithmetic swaps their
order, so suppression keeps the other one. Every Swift box matches a box the
reference model produced, unsuppressed, at an IoU of 0.95 or more: both
engines mark the same diver, with a slightly different outline.

## Video frames

Frames were decoded with `ffmpeg` to 8-bit RGB PNGs, which is not how the
app decodes video; colour conversion and the decoder's scaling can differ by
a few levels. The measurement treats a frame as a photo.

## Rerunning

```bash
.venv/bin/python -I people_models.py --work build/people_work --size 384
.venv/bin/python -I fetch_people.py published --work build/people_work
.venv/bin/python -I fetch_people.py photos --work build/people_work
.venv/bin/python -I fetch_people.py videos --work build/people_work
SUBMERSION_APP=../submersion vision_cli/build.sh build/people_work/species_vision
.venv/bin/python -I fetch_people.py boxes --size 384 --set public --work build/people_work
.venv/bin/python -I people_score.py --labels testdata/people/labels-384.csv \
    --misses testdata/people/misses.csv --choose
.venv/bin/python -I add_people.py --manifest build/people_work/published/manifest.json \
    --models build/people_work/models/384 --block testdata/people/block.json \
    --out build/people_work/pack
```

`published` fetches the 2026.11.20.0513 manifest (checked against the pin in
`add_people.py`) and its Core ML models, which the vision tool runs beside
the diver model. `photos` and `videos` fetch exactly what `public.csv` lists
and leave it as it is. `boxes` measures only the images it credits, less
those in `excluded.csv`; `fetch_people.py measured` prints that list, the
input to `people_engines.py predraw`.

`boxes` writes fresh blank label files only when none exist; the committed
labels are matched to boxes by image and box number, so a rerun on another
machine should be compared box by box before reusing them.

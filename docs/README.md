# Pipeline runbooks

How to rebuild, measure, train and publish the species pack. Each page is a
procedure for one kind of work; this page says which one you need.

The app's side (how a device downloads, reads and runs a pack, and the
manifest format it accepts) is in the app repository's
[species identification guide](https://github.com/submersion-app/submersion/blob/main/docs/developer/species-identification.md).
Designs, plans and findings are in the app repository too, under
`docs/design/`.

## What a pack holds

| Part | Files | Made by |
| --- | --- | --- |
| Animal detectors | `detector.<engine>.zip`, `detector-megalodon.<engine>.zip` | `build_pack.py`, `megalodon.py` |
| Classifier (BioCLIP 2's image tower) | `classifier.<engine>.zip` | `build_pack.py` |
| Candidate species | `candidates.json` | `build_pack.py` |
| Naming rows, one per candidate | `text_embeddings.f16` | `build_pack.py` (name rows) or `train_naming.py` (trained rows) |
| Where each species is recorded | `regions.bin` | `build_pack.py` |
| Names in other languages | `names.json` | `build_pack.py`, `add_names.py` |
| Diver detector | `detector-people.<engine>.zip` | `people_models.py`, `add_people.py` |
| Bars, levels, settings, credits | `manifest.json` | `manifest.py`, from a measurement |

`<engine>` is `coreml` (iPhone, iPad, Mac) or `onnx` (Android, Windows,
Linux). The live pack carries both, and so must every pack published from
now on. The older release, `2026.11.18.0356`, has Core ML models only.

The three naming files (`candidates.json`, `text_embeddings.f16`,
`regions.bin`) decide what the bars mean. A manifest carries measured bars
only for the exact bytes they were measured on; any other pack is marked
`provisional`.

## The kinds of work

| Work | When | How long | Page |
| --- | --- | --- | --- |
| Build a pack | The candidate list, a detector or the classifier changes | Minutes once GBIF and the models are cached | [build.md](build.md) |
| Measure a pack | After any build, and whenever the app's vision pipeline changes | Minutes for Core ML, about two hours for ONNX | [measure.md](measure.md) |
| Train the naming rows | To name more photos right with the same models | About a day of fetching, minutes of training | [train-naming.md](train-naming.md) |
| Rebuild the diver detector | The people model, its input size or its bar changes | An hour, plus labelling by eye | [divers.md](divers.md) |
| Publish | A pack passed its gates and the maintainer said yes | Under an hour | [publish.md](publish.md) |
| Run anything long | A fetch, a training run or a paid benchmark | Hours to days | [runs.md](runs.md) |
| Compare with cloud models | To see how the pack stands beside them | Paid, within a day | [The README](../README.md#cloud-model-benchmark) |

Fine-tuning the classifier's image tower is a further kind of work. It is
being built on a branch and has no page here yet. The pull request that
brings its scripts adds `fine-tune.md` and their rows in the index below.
`docs_test.py` fails until each new script has a row; the page itself is
for that pull request's author to write.

## What changed, and what to run

Find the row for your change. "Same version" means the published pack is
republished in place and devices keep their files; "new version" means a
new pack.

| You changed | Run | Publish as |
| --- | --- | --- |
| The candidate list (the catalogue, GBIF, `--min-images` and the like) | [Build](build.md) and [measure](measure.md) it, then [train](train-naming.md) the rows again and pass the gate: a build writes name rows, and the live pack's are trained. Add the measured entry and its findings | New version |
| A detector, any of its settings, or the shared `boxes` | Give the detector a new id (`manifest_test.py` fails otherwise), build and measure, then embed the training photos and [train](train-naming.md) the rows again: they were trained on the old detectors' crops | New version. Devices detect every photo again |
| The naming rows | [Train](train-naming.md), score the three packs on Core ML and the trained one on ONNX, and pass `gate.py`, which includes the ONNX engine's checks | New version |
| The classifier | Build, train, measure: every file that holds an embedding changes with it | New version |
| Only the naming levels | `relevel_manifest.py` on the published manifest ([publish.md](publish.md#the-naming-levels)) | Same version, manifest only |
| Only the names in other languages | `add_names.py` on the published manifest ([publish.md](publish.md#names-in-other-languages)) | Same version, `names.json` and the manifest |
| The diver detector | [Divers](divers.md): convert, measure, check the engines, `add_people.py` | Same version, the two models and the manifest |
| Only credits | Rewrite the published manifest with `manifest.py` ([publish.md](publish.md#credits)) | Same version, manifest only |
| The app's `VisionPipeline.swift`, or its ONNX pipeline | `vision_cli/check_merge.sh`, then measure again: the bars were measured through that code | Nothing if the results hold; a new version if the bars move |
| ONNX Runtime's version in the app | Move the pin in `ort_library.py` (its URL and two hashes) and `onnxruntime` in `requirements.txt` to that version, then run the engine gate in [measure.md](measure.md#the-onnx-engine-gate). With the old pin the gate measures the old runtime | Nothing if it passes |
| `naming.py` or the app's `species_namer.dart` | Regenerate `testdata/naming_vectors.json` and copy it to the app ([build.md](build.md#files-shared-with-the-app)) | Nothing by itself |
| `region_grid.py` or the app's `region_grid.dart` | Regenerate `testdata/region_vectors.json` and copy it to the app | Nothing by itself |
| The accuracy test set | Every measured entry was measured on the old list: draw the set, then measure every pack you still build ([measure.md](measure.md#drawing-a-new-test-set)) | New versions |

## Rules that always hold

- **Only the maintainer publishes.** A release, a republish and a change to
  which release is latest each need the maintainer's yes, every time.
- **Measured bars only.** A manifest that says `"provisional": true` is
  never published.
- **Start from what is published.** For a republish, download the live
  manifest from its release and change that. A local copy can be stale.
- **A downloaded pack changes data, never features.** A pack that needs app
  code an older app lacks raises the manifest format, so that app refuses it.
- **A detector's id changes with any of its settings.** The app compares
  ids to decide whether to detect again.
- **Photos are never committed.** The test set and the training set are
  lists of openly licensed photos; the photos live in work folders.
- **Long runs keep a log.** See [runs.md](runs.md).

## Every script

Tests (`*_test.py`) sit beside what they test and are left out. The Swift
sources in `vision_cli/` are built by the two shell scripts listed here.

### Entry points

| Script | What it does | Page |
| --- | --- | --- |
| `build_pack.py` | Builds a pack: models for both engines, candidates, name rows, regions, names, manifest | [build.md](build.md) |
| `megalodon.py` | Fetches, converts and checks FathomNet's Megalodon | [build.md](build.md#megalodon) |
| `fetch_testset.py` | Fetches the accuracy test photos, or draws a new test set | [measure.md](measure.md) |
| `score.py` | Scores a pack on the test set and chooses its bars | [measure.md](measure.md) |
| `engine_gate.py` | Gates a pack's ONNX engine against its Core ML engine | [measure.md](measure.md#the-onnx-engine-gate) |
| `engine_compare.py` | Compares two ONNX runs crop by crop, a Mac's and a PC's | [measure.md](measure.md#a-pc-against-the-mac) |
| `fetch_training.py` | Fetches, selects and embeds the training photos | [train-naming.md](train-naming.md) |
| `train_naming.py` | Trains the naming rows and writes the trained pack | [train-naming.md](train-naming.md) |
| `gate.py` | Decides whether a trained pack may ship | [train-naming.md](train-naming.md#the-gate) |
| `people_models.py` | Fetches and converts the diver detector for both engines | [divers.md](divers.md) |
| `fetch_people.py` | Builds the diver test set and its candidate boxes | [divers.md](divers.md) |
| `people_labels.py` | Validates the judged diver labels | [divers.md](divers.md) |
| `people_score.py` | Measures the diver detector and chooses its numbers | [divers.md](divers.md) |
| `people_engines.py` | Checks that both engines find the same divers | [divers.md](divers.md#the-engines) |
| `add_people.py` | Adds the diver detector to the published pack | [divers.md](divers.md#adding-it-to-the-pack) |
| `relevel_manifest.py` | Adds measured naming levels to a published manifest | [publish.md](publish.md#the-naming-levels) |
| `add_names.py` | Adds names in other languages to a published pack | [publish.md](publish.md#names-in-other-languages) |
| `benchmark.py` | Compares the pack with cloud vision models | [The README](../README.md#cloud-model-benchmark) |
| `naming.py` | The app's namer in Python; writes the naming vectors | [build.md](build.md#files-shared-with-the-app) |
| `region_grid.py` | The region grid; writes the region vectors | [build.md](build.md#files-shared-with-the-app) |
| `no_dashes.py` | Fails on an em-dash or en-dash in a tracked file | [build.md](build.md#tests) |
| `vision_cli/build.sh` | Builds the vision tool from the app's `VisionPipeline.swift`; the scorer and the diver scripts run it | [measure.md](measure.md), [divers.md](divers.md) |
| `vision_cli/check_merge.sh` | Checks the app's box merge against `boxes.py` | [build.md](build.md#files-shared-with-the-app) |

### Modules the entry points use

| Script | What it holds |
| --- | --- |
| `app_repo.py` | Where the app's checkout is (`SUBMERSION_APP`) |
| `models.py` | Fetching and converting the fish detector and the classifier, and embedding names |
| `onnx_models.py` | ONNX helpers: 16-bit weights, the zip layout, conversion checks |
| `ort_library.py` | ONNX Runtime's macOS library, for scoring the ONNX engine on a Mac |
| `candidates.py` | The candidate list's rules |
| `regions.py` | Where each candidate is recorded, from GBIF's density maps |
| `names.py` | Choosing one common name per language |
| `manifest.py` | The manifest, its measured entries (`NAMING_MEASURED`) and every republish |
| `boxes.py` | Merging two detectors' boxes, as the app does |
| `testset.py` | The rules that choose the accuracy test photos |
| `bars.py` | Choosing the naming bars from scored crops |
| `levels.py` | The naming levels below a pack's own bars |
| `metrics.py` | The numbers in the accuracy report |
| `report.py` | The scorer's `report.md` |
| `training_set.py` | Which photos the naming rows train and validate on |
| `people_testset.py` | The rules that choose the diver test set |
| `bench_answers.py` | The benchmark's stored answers |
| `bench_grading.py` | Grading a model's answer through GBIF |
| `bench_measures.py` | The benchmark's numbers |
| `bench_photos.py` | Which photos the benchmark compares on |
| `bench_providers.py` | The benchmark's providers |
| `bench_report.py` | The benchmark's report and history |

## Keeping these pages true

A pull request that adds a script, renames one or changes what a command
needs changes its page in the same pull request. `docs_test.py` runs in CI
with the other tests and fails when a script is missing from the index
above, when a page names or runs a script that is gone, or when a link
leads to no file or to no heading.

When a run teaches something a page should have said (a step that failed, a
figure that was wrong, a limit nobody wrote down), fix the page before the
run's findings are written, while the reason is fresh.

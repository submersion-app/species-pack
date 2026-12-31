# Building a pack

A build turns pinned model sources, the app's species catalogue and GBIF
into a pack folder: models for both engines, the candidate list, a naming
row per candidate, the region table, names in other languages and a
manifest. A fresh build's bars are provisional until it is
[measured](measure.md).

## Setting up

The pipeline needs a Mac (the Core ML conversions and the scorer's vision
tool run only there), Python 3.14, about 3 GB for its tools and models, and
a checkout of [the app](https://github.com/submersion-app/submersion): a
clone called `submersion` beside this repository, or any checkout named
with `SUBMERSION_APP`. It reads the app's species list and builds the app's
own `VisionPipeline.swift` into its vision tool, so which checkout it reads
decides what is measured. Name it on purpose when you have several.

```bash
python3.14 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

Megalodon needs one more package, used offline only to define its layers
(it is AGPL-3.0):

```bash
.venv/bin/pip install ultralytics
```

Work folders go in `build/`, which git ignores. A run that lasts hours
belongs in a folder outside the repository instead: see [runs.md](runs.md).

## Megalodon

A pack that carries Megalodon (`--detectors megalodon` or `both`, as the
published packs do) takes it from a work folder, so convert it before the
build, once for each engine. Each conversion is checked against PyTorch on
any photo with an animal in it:

```bash
.venv/bin/python -I megalodon.py convert megalodon-2024 --check-image PHOTO
```

```bash
.venv/bin/python -I megalodon.py convert-onnx megalodon-2024 --check-image PHOTO
```

`convert` fetches the pinned checkpoints, opens them with torch's safe
loader and an allowlist of the layer classes they hold, and writes 16-bit
Core ML. `convert-onnx` writes the ONNX model with 16-bit weights. A build
that needs one of them and does not find it stops and says which. Both
write to `build/species_accuracy_work` (`--work` to change it), where the
scorer looks too. The scorer's vision tool compiles a model package once
and deletes it, so the scorer hands the tool a copy
(`<work>/models/megalodon-2024-tool/`) and the package itself stays for
building a pack.

## The build

```bash
.venv/bin/python build_pack.py --out build/species_pack --detectors both
```

It downloads the models from pinned sources and checks their hashes,
converts them for Core ML and ONNX, builds the candidate list from the
app's catalogue and GBIF (the species most photographed there, then the
species divers record most in shallow surveys, which BioCLIP 2 names from
their names alone, so they need no photos), embeds every candidate's name,
and maps where each species has been recorded from GBIF's density maps.
GBIF responses and converted models are kept in `build/species_pack_work`
(`--work` to change it), so a second run is quick.

Options:

- `--detectors cfd|megalodon|both` (default `cfd`) chooses the detectors
  the pack carries: the Community Fish Detector, FathomNet's Megalodon, or
  both, whose boxes the app merges. The published packs carry both. The
  pack credits only the detectors it carries, and fits crops as they were
  measured: centre crop with the fish detector or both, pad-to-square with
  Megalodon alone.
- `--megalodon-work` names the work folder Megalodon was converted in, when
  it is not the default above.
- `--engines coreml,onnx` (both by default) chooses the engines to build
  models for. A pack to publish carries both.
- `--max-candidates N` (default 10000) caps the candidate list. A small
  number makes a quick pack for development. Photographed species fill it
  first, so a small pack leaves out the species that come only from
  surveys.
- `--min-images N` (default 50) is how many photographed observations a
  species needs on GBIF to be a candidate.
- `--min-survey-records N` (default 50) is the other way in: how many
  human observations at 0 to 40 m a species needs, photographed or not.
  Only sightings count (monitoring programmes also publish a row for every
  species not seen), and records without a depth do not.
- `--skip-models` reuses the converted models in the work folder.
- `--version` names the pack; it defaults to the UTC date and time, so two
  builds on one day are two versions.

A rebuild fetches GBIF again unless the work folder still holds its
responses, and GBIF's answers move: a rebuilt candidate list can differ
from the published one, and then no measured entry matches it. To change
only the credits of a published pack, never rebuild: see
[publish.md](publish.md#credits).

## What a build does not carry

- **Measured bars.** The manifest says `"provisional": true` until the
  scorer has measured exactly these naming files and the measured entry is
  in `manifest.py`. See [measure.md](measure.md#writing-the-bars-into-the-manifest).
- **Trained naming rows.** `build_pack.py` writes name rows. A trained
  pack is derived from a built one: see [train-naming.md](train-naming.md).
- **The diver detector.** `manifest.py`'s `build_manifest` writes no
  `peopleDetector` block, and `add_people.py` accepts only the published
  manifest it was measured beside. A pack built from scratch reaches
  devices without the diver model unless the block is carried over on
  purpose: see [divers.md](divers.md#a-new-pack-version).

## Files shared with the app

Three things are written twice, here and in the app, and checked against
each other. After a change on this side, regenerate the shared file and
copy it to the app's `test/features/species_id/domain/fixtures/`;
`contract_test.py` fails while the two copies differ.

| Here | In the app | Shared file |
| --- | --- | --- |
| `naming.py` | `lib/features/species_id/domain/services/species_namer.dart` | `testdata/naming_vectors.json` |
| `region_grid.py` | `lib/features/species_id/domain/services/region_grid.dart` | `testdata/region_vectors.json` |
| `boxes.py` | the merge in `VisionPipeline.swift` | checked by `vision_cli/check_merge.sh` |

```bash
python3.14 naming.py --write-vectors testdata/naming_vectors.json
```

```bash
python3.14 region_grid.py --write-vectors testdata/region_vectors.json
```

`vision_cli/check_merge.sh` builds the app's Swift merge and checks it
against `boxes.py`'s cases, on a Mac. This repository's CI runs it against
the app's main branch; the app's CI runs it whenever its vision plugin
changes.

The manifest is the third contract. Its format, and what the app does with
each block, is described in the app's guide under
[The manifest](https://github.com/submersion-app/submersion/blob/main/docs/developer/species-identification.md#the-manifest).
`manifest_test.py` pins each detector's settings to its id, and checks
that every measured entry's findings file exists on the app's main branch.

## Tests

The pure parts have tests that CI runs on every pull request, with the
standard library and numpy; the ones that need torch skip without it:

```bash
for test in *_test.py; do SUBMERSION_APP=../submersion python3.14 -I "$test"; done
```

`no_dashes.py` is the writing rule: no em-dash or en-dash in a tracked
file. CI runs it after the tests.

```bash
python3.14 -I no_dashes.py
```

## Trying a pack in the app

Serve the pack folder, then, in another terminal and in the app's
checkout, point a development build of the app at its manifest:

```bash
cd build/species_pack && python3.14 -m http.server 8765
```

```bash
flutter run -d macos --dart-define=SPECIES_PACK_MANIFEST_URL=http://localhost:8765/manifest.json
```

Then open Settings, Data, Photos and videos, Species identification, and
download the model. Opening a photo in the viewer analyses it. For a phone,
serve from the Mac's `.local` name and use a release build.

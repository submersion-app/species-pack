# Submersion species pack

The model pack behind marine life identification in
[Submersion](https://github.com/submersion-app/submersion), a dive log app:
fish detectors and a species classifier as Core ML models, the candidate
species with their name embeddings, a table of where each species has been
recorded, and the confidence bars the app names a species at. The app
downloads the pack when a diver chooses Download in its settings;
identification then runs on the device.

This repository holds the pipeline that builds, scores and checks the pack.
Its releases are what the app downloads.

## Releases

Each pack is a release tagged with its version. The app reads the latest
release's manifest:

```
https://github.com/submersion-app/species-pack/releases/latest/download/manifest.json
```

and fetches each file the manifest lists from the same place, checking its
size and SHA-256. A pack under test is a pre-release, which the app never
sees. Publishing a pack makes it the latest release; rolling back marks an
older one latest.

Each release's notes list its parts' credits and licences.

`names.json` holds common names in the app's other languages for the
candidates outside the app's built-in catalogue, from GBIF and iNaturalist
(`names.py`). It is not one of the naming files, so it never changes the
measured bars. `add_names.py` adds it to a published pack under the same
version; a device that has the pack then downloads only that file.

## The diver detector

The pack can also carry a diver detector, which marks the people in a
photo or video frame so the diver can name each one by hand (submersion
issue #5887). It is the general-purpose RF-DETR Nano trained on COCO
(Roboflow, Apache-2.0), of which only the person class is read, converted
for both engines (`people_models.py`). Its numbers in the manifest's
`peopleDetector` block come from a judged test set of openly licensed
Commons photos and video frames; `testdata/people/report.md` has the
measurement and how to rerun it, and `add_people.py` adds the block, the
two model files and the credit to a published manifest.

```bash
.venv/bin/python -I people_models.py --work build/people_work --size 384
.venv/bin/python -I fetch_people.py published --work build/people_work
SUBMERSION_APP=../submersion vision_cli/build.sh build/people_work/species_vision
.venv/bin/python -I fetch_people.py photos --work build/people_work
.venv/bin/python -I fetch_people.py videos --work build/people_work
.venv/bin/python -I fetch_people.py boxes --size 384 --set public --work build/people_work
.venv/bin/python -I people_score.py --labels testdata/people/labels-384.csv \
    --misses testdata/people/misses.csv --choose
.venv/bin/python -I add_people.py --manifest build/people_work/published/manifest.json \
    --models build/people_work/models/384 --block testdata/people/block.json \
    --out build/people_work/pack
```

## Running the pipeline

The pipeline builds the app's own `VisionPipeline.swift` into its vision
tool, so the scorer measures exactly what ships, and it reads the app's
species list. It needs a checkout of
[the app](https://github.com/submersion-app/submersion): a clone called
`submersion` beside this repository, or any checkout named with
`SUBMERSION_APP`. Work folders go in `build/`; a run that lasts hours gets
a folder of its own outside the repository ([docs/runs.md](docs/runs.md)).

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
SUBMERSION_APP=../submersion .venv/bin/python -I score.py --pack PACK
```

The tests run with the standard library and numpy; the ones that need
torch skip without it:

```bash
for test in *_test.py; do SUBMERSION_APP=../submersion python3.14 -I "$test"; done
```

## Runbooks

[docs/](docs/README.md) says how to do each kind of work and which one a
change needs:

- [Building a pack](docs/build.md)
- [Measuring a pack](docs/measure.md), and the gate its ONNX engine passes
- [Training the naming rows](docs/train-naming.md)
- [The diver detector](docs/divers.md)
- [Publishing](docs/publish.md), with the release checklist
- [Long runs](docs/runs.md): work folders, the run log, pausing and
  resuming

How the app downloads, reads and runs a pack is in the app repository, at
`docs/developer/species-identification.md`.

## Cloud model benchmark

`benchmark.py` asks cloud vision models to name the species in the
held-out underwater test photos and compares them with the pack on the
same photos, with what each model costs. Each full run adds a record to
`benchmarks/history.jsonl`, shown in `benchmarks/README.md`. The design is
in the app repository, at
`docs/design/specs/2026-12-07-marine-life-cloud-model-benchmark-design.md`.

It needs the photos (`fetch_testset.py photos-from-csv`), the pack scored
with `score.py --pack PACK`, and the photos fingerprinted once:

```bash
python3.14 -I benchmark.py fingerprint
```

A model is `provider:model[:key=value]`, for example
`claude:claude-opus-5-5:effort=medium`. Claude needs `pip install
anthropic` and `ant auth login` or `ANTHROPIC_API_KEY`. A trial on a few
photos asks directly and leaves the history alone; a full run uses batches
at half price. Both print the estimated cost and ask before any paid call:

```bash
python3.14 -I benchmark.py run --pack PACK --models claude:claude-haiku-5-5,claude:claude-opus-5-5 --limit 60
python3.14 -I benchmark.py run --pack PACK --models claude:claude-haiku-5-5,claude:claude-opus-5-5
```

`--max-usd` stops a run whose estimate is over a ceiling; it checks the
estimate, not actual spend, and the first run guesses the tokens per photo,
so a trial first makes later estimates closer. Answers are stored under
`build/benchmark/`, so a rerun pays only for what is new, and `benchmark.py report` redraws the report from them. Prices,
and each model's training cutoff when known, are in
`benchmarks/prices.json`.

## Licence

The code is under the GNU General Public License v3.0, as the app is. See
[LICENSE](LICENSE).

Each release holds two kinds of material:

- **Models and data from others** keep their own terms, listed in that
  release's notes and in the manifest's `credits`.
- **What this project compiled** is under the
  [Creative Commons Attribution-NonCommercial 4.0 International licence](https://creativecommons.org/licenses/by-nc/4.0/)
  (CC BY-NC 4.0). That covers the confidence bars, naming levels and model
  settings in `manifest.json`; the choice of candidate species, their
  categories and catalogue links in `candidates.json`; the region grid in
  `regions.bin`; the selection of names in `names.json`; and the photo index
  in `training_photos.csv`. The trained naming rows in `text_embeddings.f16`
  are CC BY-NC 4.0 as well, as their training photos' licences allow.

CC BY-NC 4.0 applies only to this project's own contribution. The species
names, occurrence counts and photo credits inside those files keep their
sources' terms; GBIF's data, for one, stays reusable under CC0 and CC BY 4.0
when taken from GBIF.

Credit it as: "Submersion species pack, version <version>,
https://github.com/submersion-app/species-pack, CC BY-NC 4.0."

New packs carry this as the "Submersion species pack" entry in the manifest's
`credits` (`build_pack.py`), so the app's credits screen shows it too.

## History

The pipeline moved here from `tool/species_pack/` in the app repository, with
its history (submersion-app/submersion#4769). Pull request numbers in older
commit messages refer to the app repository, and so do paths under `docs/`
in comments and docstrings.

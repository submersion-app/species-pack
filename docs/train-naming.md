# Training the naming rows

A pack's naming rows can be trained on iNaturalist photos instead of read
from BioCLIP 2's species names. The trained pack is the base pack with one
file changed: `text_embeddings.f16` holds one trained row per candidate, so
the app names with it unchanged. Pack `2026.11.20.0513` was made this way
from `2026.11.18.0356`.

The design, the findings of the first run and a runbook that says what a
good result of each step looks like are in the app repository:

- `docs/design/specs/2026-11-18-marine-life-naming-layer-design.md`
- `docs/design/findings/2026-11-20-marine-life-naming-layer.md`
- `docs/design/plans/2026-11-18-marine-life-naming-layer-runbook.md`

This is a long run: read [runs.md](runs.md) first and keep its log. In the
commands below `$DATA` is the run's work folder, outside the repository,
and `$BASE` is the base pack's folder. The commands run in this
repository.

## The base pack

`train_naming.py` reads the base pack's `text_embeddings.f16` as BioCLIP
2's name rows. Training starts at them, is pulled back towards them, and
leaves them in place for every candidate with no photos. So the base must
be an untrained pack:

- a pack `build_pack.py` built ([build.md](build.md)), which has models
  for both engines and `names.json`; or
- the published untrained pack, `2026.11.18.0356`, which has Core ML
  models only and no `names.json`.

The live pack, `2026.11.20.0513`, holds trained rows. Do not use it as the
base. Nothing stops the run, but its "name rows" would be trained rows, the
candidates with no photos would be scaled a second time, and the manifest
would credit the training photos twice.

A trained pack is the base's files with new rows: it has what the base has
and nothing more. Read the base's `manifest.json` before the fetch and note
what it lacks, because each part must be there before the pack is
published:

- **ONNX models.** Without them Android, Windows and Linux get no model.
  A `build_pack.py` build has them.
- **`names.json`.** A `build_pack.py` build has it; `add_names.py` adds it
  to a manifest that lacks it ([publish.md](publish.md#names-in-other-languages)).
- **The diver detector.** No untrained pack has it: see
  [divers.md](divers.md#a-new-pack-version).

The gate compares the trained pack with this base, not with the live pack.
To see how it stands against the live pack, score that too
([measure.md](measure.md)).

The fetch resumes where it stopped; training reruns from the start in
minutes; the scorer reuses its cached vision runs.

## What stays fixed

Training changes the rows and nothing else. The detectors, the classifier,
the candidates and the regions stay byte for byte the base pack's, and
`gate.py` refuses a trained pack where they do not. Keep one app checkout
for the whole run (name it with `SUBMERSION_APP`): the training photos are
embedded through that checkout's `VisionPipeline.swift`, and the scorer
must measure through the same code.

## 1. Fetch, select and embed the training photos

```bash
caffeinate -i .venv/bin/python -I fetch_training.py all --wait --pack $BASE --set testdata/accuracy_set.csv --work $DATA/training
```

Three stages, each resumable, run in order by `all`:

- **lists:** one iNaturalist request per candidate (research grade, wild, a
  training licence, newest first), each observation's name checked against
  GBIF to the candidate it belongs to.
- **select:** the leak guard (nothing from the test set), the validation
  observers and the caps (`training_set.py`), into `selected.json`.
- **embed:** per batch of photos, download, run the app's vision pipeline
  (both detectors, centre crop, the classifier), keep the largest box's
  embedding, delete the photos. The disk holds one batch at a time.

It stays at one iNaturalist request a second and under 9,500 a day, and
under 20 GB a day of photos from any host but iNaturalist's AWS Open Data
bucket, which states no limit and is not counted. A stage that reaches a
limit stops and says to run it again tomorrow; with `--wait` it sleeps to
the next UTC day and carries on. `--limit N` fetches only the first N
candidates, for a dry run.

The first run took about a day: 7 hours of lists, then 17 hours for about
225 GB of photos, paced by the connection (about 6 MB/s). A photo gone
from the bucket is skipped. A photo whose download may work later (a
network failure) leaves its batch unfinished: run the stage once more
before training, and check the log says every batch is done.

## 2. Train the shipped rows

```bash
.venv/bin/python -I train_naming.py --base $BASE --training $DATA/training --out $DATA/pack-trained
```

One row per candidate, starting at its name row. Training is cross-entropy
over every candidate plus a pull back toward the name rows; rows of
candidates with no training photo stay their name rows. It chooses the
pull, the epochs, a blend with the name rows and an overall sharpness on
the validation photos (post-cutoff photos of observers kept out of
training), never on the test set, and writes the trained pack with
provisional bars. Beside the pack, not in its manifest: `training.json`
(settings, seed, counts) and `training_photos.csv` (each training photo and
its credit).

## 3. Train the rare-species check rows

The check pack is trained at the shipped rows' settings without the test
set's held-back species, to see what the trained rows do to an animal they
never saw. It is never shipped:

```bash
.venv/bin/python -I train_naming.py --base $BASE --training $DATA/training --out $DATA/pack-check --exclude-held-back testdata/accuracy_set.csv --settings-from $DATA/pack-trained
```

## 4. Score the packs

Score the base pack and the trained pack on the test photos, as in
[measure.md](measure.md). Fetch the photos into the baseline's work folder
once, and link that folder's `photos` into the others:

```bash
.venv/bin/python -I fetch_testset.py photos-from-csv --work $DATA/score-baseline
```

```bash
for w in score-trained score-check; do mkdir -p $DATA/$w && ln -sfn $DATA/score-baseline/photos $DATA/$w/photos; done
```

```bash
.venv/bin/python -I score.py --pack $BASE --work $DATA/score-baseline
```

```bash
.venv/bin/python -I score.py --pack $DATA/pack-trained --work $DATA/score-trained
```

The other two runs are named at the trained pack's measured bars.
`--naming-from` reads a pack folder's `manifest.json`, so write the trained
pack's manifest into `$DATA/score-trained/bars-pack` with its `naming`
block replaced by the `naming` of the pair's `measured` entry. The entry's
`cropFit` must be `centreCrop`, the fitting the packs use; otherwise its
bars are not the ones the gate or the app would read:

```bash
python3.14 - <<'EOF'
import json, os
d = os.environ["DATA"]
r = json.load(open(f"{d}/score-trained/results.json"))
both = [m for m in r["measured"] if len(m["detectorIds"]) == 2][0]
assert both["cropFit"] == "centreCrop", both["cropFit"]
m = json.load(open(f"{d}/pack-trained/manifest.json"))
m["naming"] = both["naming"]
os.makedirs(f"{d}/score-trained/bars-pack", exist_ok=True)
json.dump(m, open(f"{d}/score-trained/bars-pack/manifest.json", "w"), indent=1)
EOF
```

Score the check pack at those bars:

```bash
.venv/bin/python -I score.py --pack $DATA/pack-check --work $DATA/score-check --naming-from $DATA/score-trained/bars-pack
```

When the trained pack has ONNX models, score it on the ONNX engine at the
same bars. The results go in `$DATA/score-trained/onnx`. This run needs
Flutter and took about two hours in December 2026; see
[measure.md](measure.md#the-onnx-engine-gate) for what it runs:

```bash
.venv/bin/python -I score.py --pack $DATA/pack-trained --work $DATA/score-trained --engine onnx --naming-from $DATA/score-trained/bars-pack
```

## The gate

For a pack with ONNX models the gate compares the two engines at the bars
the pack itself carries, and stops while those are provisional. Give the
trained pack's manifest its measured bars first, keeping the provisional
one:

```bash
cp $DATA/pack-trained/manifest.json $DATA/pack-trained-manifest.provisional.json
```

```bash
cp $DATA/score-trained/bars-pack/manifest.json $DATA/pack-trained/manifest.json
```

Then run the gate. Leave `--trained-onnx` out for a pack with no ONNX
models; the gate refuses it there:

```bash
.venv/bin/python -I gate.py --baseline $DATA/score-baseline --trained $DATA/score-trained --check $DATA/score-check --baseline-pack $BASE --trained-pack $DATA/pack-trained --check-pack $DATA/pack-check --trained-onnx $DATA/score-trained/onnx --set testdata/accuracy_set.csv
```

It first confirms the inputs: each scoring was made on its pack (its
version and every file's hash), the runs cover the same photos, the check
pack and the ONNX run were named at the trained pack's bars, both trained
packs were built from the base pack, and the check pack held back exactly
the test set's held-back species at the shipped rows' settings.

It exits 0 when the trained pack may ship, and writes its verdict to
`gate.json` in the trained pack's scores. That needs all of these on the
pair of detectors at centre crop:

1. significantly more held-out natural photos named right than the base
   pack (paired McNemar test, p < 0.05);
2. a confident bar with a location, chosen on the tune half as proven 95%
   right, that survives the held-out gate;
3. no animal group named right significantly less often;
4. junk named on at most 2% of the tune half's junk crops;
5. at most 2% of the held-back species' photos named confidently wrong;
6. for a pack with ONNX models, the ONNX engine's four checks against
   Core ML, the same ones [measure.md](measure.md#the-onnx-engine-gate)
   describes.

A pack that fails is not shipped. Do not move a bar, drop a group or draw
new test photos to get it through: record the result in the findings, and
change the training.

## After a pass

1. Write the findings in the app repository's `docs/design/findings/` and
   get them onto its main branch.
2. Add the pair's `measured` entry to `NAMING_MEASURED` in `manifest.py`,
   with `findings` naming that file. `manifest_test.py` checks the file
   exists on the app's main, so the findings land before the pull request
   here can pass.
3. Rewrite the trained pack's manifest from that entry, with the command
   in [measure.md](measure.md#writing-the-bars-into-the-manifest). It then
   carries the measured bars and levels as a published manifest does, in
   place of the copy made for the gate.
4. Check the manifest against what the base lacked: models for both
   engines, `names.json`, and the diver detector
   ([divers.md](divers.md#a-new-pack-version)).
5. [Publish](publish.md), with `training_photos.csv` uploaded beside the
   pack. The manifest does not list it, but the trained credit links it.

## Licence

The trained file is credited CC BY-NC 4.0, since most of its photos carry
that licence. `build_pack.py` still builds the untrained pack, the open
alternative.

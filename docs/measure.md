# Measuring a pack

The naming bars in a pack come from a measurement on photos the pack has
never seen. This page covers the measurement on Core ML, writing its bars
into the manifest, the naming levels, and the gate the ONNX engine passes.

The design is the app repository's
`docs/design/specs/2026-11-17-marine-life-identification-measured-accuracy-design.md`;
each measurement is reported in its `docs/design/findings/`.

Everything here runs on a Mac, in the venv from [build.md](build.md), with
`ultralytics` installed for Megalodon.

## The test set

The test set is a list of openly licensed iNaturalist and Wikimedia Commons
photos, `testdata/accuracy_set.csv`. The photos themselves are never
committed. Half of the natural sample is the tune half, where bars are
chosen; the other half is held out, where they are checked.

## Measuring again on the same photos

After a candidate list change, a new pack or a change to the app's vision
pipeline, fetch what the committed list names into the work folder
(`build/species_accuracy_work` by default, `--work` to change it), convert
Megalodon when the pack does not carry it (the scorer takes it from the
pack when it does), and score the pack:

```bash
.venv/bin/python -I fetch_testset.py photos-from-csv
```

```bash
.venv/bin/python -I megalodon.py convert megalodon-2024 --check-image PHOTO
```

```bash
.venv/bin/python -I score.py --pack build/species_pack
```

The scorer runs the app's own Swift pipeline through a small command-line
tool (`vision_cli/`, built from the app checkout's `VisionPipeline.swift`),
once per detector set (the fish detector, Megalodon, both) and crop
fitting. The pack must carry the fish detector; Megalodon comes from the
pack, or from its converted model when the pack has none. The pair runs
through the pipeline's own merge, and the run stops unless every photo's
merged boxes equal `boxes.py`'s merge of that run's per-detector boxes.

It names every crop with `naming.py`, chooses bars on the tune half, checks
them on the held-out half, and writes `report.md` and `results.json` to the
work folder. It recommends a detector set only if the set returns a box in
at least 70% of held-out photos in every animal group. The vision runs are
cached in the work folder, so scoring a second pack with the same models is
quicker than the first.

On the maintainer's Mac in December 2026, scoring one pack on Core ML took
about 12 minutes.

## Writing the bars into the manifest

`results.json` holds a `measured` entry for each detector set at its chosen
fitting. Each names its detector ids in order, classifier, fitting and
`contents`: the SHA-256 of the pack's `candidates.json`,
`text_embeddings.f16` and `regions.bin`. A pack is written with those bars
only when it is that exact pack.

1. Write the findings in the app repository's `docs/design/findings/` and
   get them onto its main branch. `manifest_test.py` checks that the file
   an entry names exists there, so the findings land first.
2. Copy the entries for packs you will build into `NAMING_MEASURED` in
   `manifest.py`, with `findings` naming that file.
3. Write the pack's manifest again over the files that were measured. Do
   not build the pack again for this: a build reruns the candidate list,
   the names, the embeddings and the regions and takes a new version, so
   it can produce a different pack from the one measured. This rewrites
   only the manifest, and stops if no measured entry matches the pack's
   naming files:

   ```bash
   python3.14 -I - build/species_pack <<'EOF'
   import json, sys
   sys.path.insert(0, ".")
   import manifest as mf
   path = sys.argv[1] + "/manifest.json"
   m = json.load(open(path, encoding="utf-8"))
   new = mf.derive_manifest(m, m["files"], pack_version=m["packVersion"], credits=m["credits"])
   assert new["naming"].get("provisional") is not True, "no measured entry matches these files"
   mf.write_manifest(path, new)
   EOF
   ```

The scorer warns "update CROP_FIT" when another fitting measured better
for a detector set. `CROP_FIT` is per detector set, so changing it leaves
every pack already measured at the old fitting without bars. Ask the
maintainer before changing it.

## The naming levels

A pack can carry up to two levels below its own bars, which the diver
chooses between in the app:

| Level | Suggest bars |
| --- | --- |
| Surer | the pack's own `suggestScore` and `suggestScoreNoLocation` |
| Balanced | measured for a 75% precision target |
| Eager | measured for a 65% precision target |

`score.py` measures them with `levels.measure`, which chooses each level's
bars on the tune half after the pack's own (`bars.level_bars`): among the
bars meeting the target by the same one-sided Wilson test, the ones naming
the most animals right, ties to the higher, never above the level above
them, and held to the same 2% junk cap. While a level names too much junk,
each bar that names some is raised 0.01 until it passes.

A level is left out when it ends at the bars above it, when its held-out
interval lies wholly below its target (`bars.level_gate`), when it has no
shown figure in (0, 1], or when it shows a higher figure than the level
above it. A pack can carry one level or none.

The figure shown for a level is the lower of its held-out precisions with
and without a location (`levels.shown_precision`), so the app's settings
line never overstates for photos named without a location. The figures are
measured on held-out still photos only; no video figure has been measured.

The report's "Naming levels" table gives each level's held-out precision
and coverage both ways, the shown figure and junk named, and warns when a
shown figure is set by a side naming fewer than 30 held-out crops
(`report.SMALL_SIDE`). `results.json`'s `measured` entries carry the shown
figures as `naming.precision` and `naming.levels`; `manifest.level_problems`
checks them.

To put newly measured levels on a pack that is already published, see
[publish.md](publish.md#the-naming-levels).

## The ONNX engine gate

Android, Windows and Linux run the pack through ONNX Runtime and the app's
Dart pipeline. Every pack passes this gate before it is published: the
ONNX engine must name the test set as well as Core ML does, at the pack's
own bars.

Score the pack on each engine at its own bars, then run the gate. When
`WORK` already holds the Core ML run that measured those bars, leave the
first command out: the gate accepts that run, and running it again here
replaces its `results.json` and `report.md`.

```bash
.venv/bin/python -I score.py --pack PACK --engine coreml --naming-from PACK --work WORK
```

```bash
.venv/bin/python -I score.py --pack PACK --engine onnx --naming-from PACK --work WORK
```

```bash
.venv/bin/python -I engine_gate.py --work WORK --pack PACK
```

`--naming-from PACK` reads the bars from that pack's `manifest.json`, so
the manifest must already carry the pack's measured bars: a provisional
manifest stops the gate on a precondition.

`--engine onnx` runs the app's own code: `score.py` writes a request file
and runs the app's scoring runner
(`tool/species_vision_onnx/species_vision_onnx_test.dart` in the app's
checkout) under Flutter's test host, so photos are decoded by Flutter's own
decoder as in the app. It needs Flutter on the path, and `ort_library.py`
fetches ONNX Runtime's macOS library at a pinned hash, since the app's Mac
build carries none. The pin is this repository's own (1.28.0), not read
from the app: when the app moves to another ONNX Runtime, move the URL and
the two hashes in `ort_library.py` first, or the gate measures the old
one. Results go in `<work>/onnx`. On the maintainer's Mac in
December 2026 the ONNX run took about two hours.

The gate makes four checks on the held-out photos:

1. the pack's bars stand held out on the ONNX engine's results;
2. the ONNX engine names right no fewer photos than Core ML (paired McNemar
   test, p < 0.05 counts as fewer);
3. no animal group is significantly worse, by the same test;
4. junk is named within the pack's junk limit, and not significantly more
   often than by Core ML.

It writes `engine_gate.json` to the ONNX results folder and exits 1 on a
failure. A failure is fixed in the engine (its resizing, its precision),
never in the bars.

### A PC against the Mac

The gate measures ONNX Runtime on the Mac's processor (ARM64). A PC's (x64)
build is checked by comparing two runs of the scoring runner on the same
photos, crop by crop:

```bash
.venv/bin/python -I engine_compare.py --pack PACK REFERENCE.jsonl OTHER.jsonl
```

Each crop's embedding must agree (cosine 0.999 or more), and at least 99 in
100 crops must get the same top name and the same suggestion outcome, named
as the app names without a place.

The reference is the Mac's ONNX run, which `score.py --engine onnx` leaves
in `<work>/runs/` as `<set>_<fitting>_<version>_onnx.jsonl`, with the
request it gave the app's scoring runner beside it (`.request.json`). The
other run is that runner on the PC, on the same photos: copy the request,
change its paths, and name it in `SPECIES_VISION_REQUEST` as the app's
guide describes under "The ONNX engine".

## Drawing a new test set

This is longer, and it replaces the list every finding was measured on, so
every pack still built must be measured again afterwards. Each stage caches
in the work folder and resumes if stopped:

```bash
for stage in pool labels photos underwater review-sheets commons; do .venv/bin/python -I fetch_testset.py $stage; done
```

The junk contact sheets run both detectors, each alone; Megalodon comes
from the pack when it carries it, otherwise convert it first:

```bash
.venv/bin/python -I fetch_testset.py junk-sheets --pack build/species_pack
```

Look over the review sheets and mark each out-of-water photo in
`underwater_overrides.json` in the work folder (`{"<observation id>":
false}`), and label each junk box in `junk_labels.json` as `person`,
`scenery`, `animal` or `unclear`, keyed `detector:photo:box`. Then write
the CSV, which needs `--force` because it replaces the committed one:

```bash
.venv/bin/python -I fetch_testset.py write --force
```

The rules that choose the photos live in `testset.py`.

## Tests

The pure parts are tested in CI: `naming_test.py`, `bars_test.py`,
`metrics_test.py`, `testset_test.py`, `boxes_test.py`, `levels_test.py`,
`report_test.py` (the report's "Naming levels" section), `score_test.py`
(the measured entries for `NAMING_MEASURED`) and `engine_gate_test.py`.
The scorer itself, which needs the models and the photos, is run by hand.

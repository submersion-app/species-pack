# Publishing a pack

The app reads the latest release of this repository:
`releases/latest/download/manifest.json` first, then every file the
manifest lists, resolved next to it, each checked for its size and SHA-256.
Each pack is a release of its own, tagged with its version. Publishing a
release makes it the pack every diver's device takes.

**Only the maintainer publishes.** A new release, a republish under the
same version and a change to which release is latest each need the
maintainer's yes, asked for that one action. An earlier yes does not carry
over.

## Before a new version

Open a release issue from the "Pack release" template and tick it off as
you go. It is the record of what was checked and of the maintainer's yes.

- [ ] The manifest says `"provisional": false`.
- [ ] Its measured entry is in `NAMING_MEASURED` on main, and the findings
      it names are on the app's main branch.
- [ ] [The ONNX engine gate](measure.md#the-onnx-engine-gate) passed on
      this exact pack (`engine_gate.json`). For trained rows the ship gate
      makes the same checks, so its `gate.json` stands for it.
- [ ] For trained rows: [`gate.py`](train-naming.md#the-gate) exited 0, and
      `training_photos.csv` is ready to upload.
- [ ] The manifest was derived from the published manifest of its base,
      and the two were compared: only what should differ differs.
- [ ] The diver detector: the manifest has its `peopleDetector` block and
      lists both models, or the maintainer chose to leave it out
      ([divers.md](divers.md#a-new-pack-version)).
- [ ] The pack carries both engines' models and `names.json`.
- [ ] The release notes say what changed, list the contents and size, and
      give every part's credit and licence, this project's own data
      included.
- [ ] The maintainer said yes to publishing this version.

## Publishing

1. **Draft first.** A diver never sees a manifest whose files are still
   uploading. Upload the manifest and the files it lists, not the whole
   folder: a trained pack's folder also holds `training.json`, which is
   not published. Tag the commit the pack was built and measured with,
   not whatever main is at that moment. In the pack's folder:

   ```bash
   gh release create <version> --repo submersion-app/species-pack --draft --target <commit> --title "Marine life species pack <version>" --notes-file <notes> manifest.json $(python3.14 -c "import json; print(*[f['name'] for f in json.load(open('manifest.json'))['files']])")
   ```

   For trained rows, add `training_photos.csv` to the draft. If an upload
   stops part way the draft stays: add what is missing to it, and do not
   create it again:

   ```bash
   gh release upload <version> --repo submersion-app/species-pack <file>
   ```

2. **Compare what is there with the manifest.** Every file's size and
   digest must match its entry:

   ```bash
   gh release view <version> --repo submersion-app/species-pack --json assets
   ```

3. **Try it, when the pack changes what devices do.** Publish it as a
   pre-release, which never becomes the latest, and point a development
   build of the app at it, from the app's checkout:

   ```bash
   gh release edit <version> --repo submersion-app/species-pack --draft=false --prerelease
   ```

   ```bash
   flutter run --release --dart-define=SPECIES_PACK_MANIFEST_URL=https://github.com/submersion-app/species-pack/releases/download/<version>/manifest.json
   ```

4. **Publish.** This makes it the latest release:

   ```bash
   gh release edit <version> --repo submersion-app/species-pack --draft=false --prerelease=false --latest
   ```

5. **Check what devices will read.** The latest manifest must be the new
   one:

   ```bash
   gh release download --repo submersion-app/species-pack -p manifest.json -O - | head -5
   ```

Keep the previous release. It is the rollback.

## Rolling back

Mark an older pack release latest:

```bash
gh release edit <version> --repo submersion-app/species-pack --latest
```

Read that release's manifest first. Every device takes what it lists, so
a release without models for an engine leaves that engine's devices with
no model to download:

```bash
gh release download <version> --repo submersion-app/species-pack -p manifest.json -O - | python3.14 -c "import json, sys; m = json.load(sys.stdin); print(sorted({f['engine'] for f in m['files']}), 'names.json' in [f['name'] for f in m['files']], 'peopleDetector' in m)"
```

A full rollback prints `['all', 'coreml', 'onnx'] True True`. Release
`2026.11.18.0356` prints `['all', 'coreml'] False False`: it has Core ML
models only, no names in other languages and no diver detector, so it is a
rollback for iPhone, iPad and Mac alone, and Android, Windows and Linux
would be left without a model. Whether that is better than the pack being
rolled back is the maintainer's call.

## Republishing under the same version

Some changes need no new pack: the files a device has stay as they are,
and it takes the new manifest in place. Each has a tool that starts from
the published manifest and refuses any change but its own.

Start every one the same way, from the live manifest, never a local copy:

```bash
gh release download <version> --repo submersion-app/species-pack -p manifest.json -D published
```

and upload in the same order: any new file first, the manifest last, so
no device reads a manifest that lists a file not yet there.

```bash
gh release upload <version> --repo submersion-app/species-pack manifest.json --clobber
```

Then download the manifest from `releases/latest` and compare its digest
with the one you uploaded. Add a line to the release notes saying what was
added and when.

### The naming levels

```bash
python3.14 relevel_manifest.py --in published/manifest.json --out manifest.json
```

It refuses a pack with no measured entry, or any change but
`naming.precision` and `naming.levels`. Upload only that manifest. The
levels are optional manifest fields, so an older app names at the pack's
own bars.

### Names in other languages

`add_names.py` checks the names against the published candidates, so
download those beside the manifest first:

```bash
gh release download <version> --repo submersion-app/species-pack -p candidates.json -D published
```

```bash
python3.14 add_names.py --manifest published/manifest.json --candidates published/candidates.json --work build/names --out out/
```

Upload `out/names.json`, then `out/manifest.json`. `names.json` is not one
of the naming files, so the measured bars do not change. A device with the
pack downloads only the names.

### The diver detector

Run `add_people.py` as in [divers.md](divers.md#adding-it-to-the-pack).
Upload the two model zips, then the manifest. Installed packs offer the
model on the app's Marine life page; it downloads when the diver asks.

### Credits

To change only credits, load the published manifest, change the credits,
and write it with `manifest.write_manifest`. Do not rebuild the pack: a
rebuild fetches GBIF again and can change the naming files by a byte, and
then the measured bars no longer apply. Compare the result with the
published manifest before uploading; a device takes it in place only when
the files are byte for byte the installed ones and nothing but the levels,
their precision and the credits differ.

Anything else (a bar, a setting, a file's contents) is a new pack version.

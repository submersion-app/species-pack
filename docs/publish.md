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
      this exact pack (`engine_gate.json`).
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
   uploading:

   ```bash
   gh release create <version> --repo submersion-app/species-pack --draft --title "Marine life species pack <version>" --notes-file notes.md PACK/*
   ```

2. **Compare what is there with the manifest.** Every file's size and
   digest must match its entry:

   ```bash
   gh release view <version> --repo submersion-app/species-pack --json assets
   ```

3. **Try it, when the pack changes what devices do.** Publish it as a
   pre-release, which never becomes the latest, and point a development
   build of the app at it:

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

### Credits and other manifest fields

To change only credits, load the published manifest, change the credits,
and write it with `manifest.write_manifest`. Do not rebuild the pack: a
rebuild fetches GBIF again and can change the naming files by a byte, and
then the measured bars no longer apply. Compare the result with the
published manifest before uploading; a device takes it in place only when
the files are byte for byte the installed ones and nothing but the levels,
their precision and the credits differ.

Anything else (a bar, a setting, a file's contents) is a new pack version.

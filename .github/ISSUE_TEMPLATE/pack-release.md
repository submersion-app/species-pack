---
name: Pack release
about: Checklist for publishing a pack, new or republished
title: "Release pack <version>"
labels: []
---

Pack version:
Kind: new version / same-version republish (levels, names, diver detector, credits)
Base pack:
Run log or work folder:
Findings (app repository):

The steps are in `docs/publish.md`. Tick each as it is done.

## Before a new version

- [ ] The manifest says `"provisional": false`
- [ ] Its measured entry is in `NAMING_MEASURED` on main, and its findings are on the app's main branch
- [ ] The ONNX engine gate passed on this exact pack (`engine_gate.json`, or `gate.json` for trained rows)
- [ ] For trained rows: `gate.py` exited 0, and `training_photos.csv` is ready
- [ ] The manifest was derived from the published manifest of its base, and the two were compared
- [ ] Diver detector: the manifest has `peopleDetector` and lists both models, or the maintainer chose to leave it out
- [ ] Both engines' models and `names.json` are in the pack
- [ ] Release notes: what changed, contents and size, every credit and licence

## Before a same-version republish

- [ ] Started from the manifest downloaded from the release, not a local copy
- [ ] The tool for this change wrote the new manifest (`relevel_manifest.py`, `add_names.py`, `add_people.py`), or only credits changed
- [ ] Compared with the published manifest: only what should differ differs

## Publishing

- [ ] The maintainer said yes to publishing this (link the comment)
- [ ] Draft release holding the manifest and the files it lists, or new files uploaded before the manifest
- [ ] Every asset's size and digest matches the manifest
- [ ] Tried on a development build, where the pack changes what devices do
- [ ] Published; `releases/latest/download/manifest.json` is the new manifest
- [ ] The previous release is kept, and what a rollback to it would lack is known (engines, names, diver detector)
- [ ] Release notes say what was added and when

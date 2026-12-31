# Species pack: development guide

This repository builds, measures and publishes the model pack behind marine
life identification in [Submersion](https://github.com/submersion-app/submersion).
Its releases are what the app downloads.

## Start here

- `docs/README.md` says which runbook a change needs and indexes every
  script. Read it before running the pipeline.
- The app's side (the manifest format, what a device does with a pack) is
  in the app repository's `docs/developer/species-identification.md`.
  Designs, plans and findings are in its `docs/design/`.

## Rules

- **Never publish without the maintainer's yes.** Creating a release,
  uploading to one, editing which release is latest and deleting one all
  change what every diver's device downloads. Ask for each action; an
  earlier yes does not carry over. Building and measuring locally need no
  yes.
- **Long runs start on the maintainer's yes and keep a log.** Follow
  `docs/runs.md`: one work folder per run outside the repository, an
  `env.sh`, and a `progress.md` written as things happen. Before resuming a
  step, check it is not already running.
- **Start a republish from the published manifest**, downloaded from its
  release, never a local copy.
- **Never move a bar, drop a group or change the test set to get a pack
  through a gate.** A failed gate is a finding.
- **A script and its page change together.** `docs_test.py` fails when a
  script is not in the index in `docs/README.md`.
- **Photos are never committed**, and neither are work folders.

## Conventions

- Python 3.14, run with `-I`. Tests are `*_test.py` beside what they test,
  standard library and numpy where they can be:
  `for test in *_test.py; do python3.14 -I "$test"; done`
- The pipeline reads the app's checkout: `SUBMERSION_APP`, or a clone
  called `submersion` beside this one. Name it on purpose when several
  exist; it decides which `VisionPipeline.swift` is measured.
- No em-dash or en-dash anywhere (`no_dashes.py`), and no emoji. Write in
  plain sentences.
- Commits, pull requests, issues, comments and release notes never mention
  Claude, Claude Code or Anthropic, in a trailer, a "generated with" line or
  a session link.

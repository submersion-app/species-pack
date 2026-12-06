#!/usr/bin/env python3
"""Adds common names in the app's languages to a published pack.

Writes `names.json` for the pack's candidates and a manifest of the same
pack version that lists it, so a device that has the pack downloads only
the names (submersion issue #5448). The naming files and every other file
stay as published, and so do the measured bars.

    python3.14 add_names.py --manifest published.json \\
        --candidates candidates.json --work work/ --out out/
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import manifest as pack_manifest  # noqa: E402
import names as pack_names  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", required=True, help="the published manifest.json")
    parser.add_argument("--candidates", required=True, help="the published candidates.json")
    parser.add_argument("--work", required=True, help="where fetched names are cached")
    parser.add_argument("--out", required=True, help="where names.json and manifest.json are written")
    args = parser.parse_args(argv)
    with open(args.manifest, encoding="utf-8") as fh:
        published = json.load(fh)
    # Names for another pack's candidates would be published under this one.
    try:
        pack_manifest.check_file(published, "candidates.json", args.candidates)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    with open(args.candidates, encoding="utf-8") as fh:
        rows = json.load(fh)
    os.makedirs(args.out, exist_ok=True)
    names_path = os.path.join(args.out, pack_manifest.NAMES_FILE)
    names = pack_names.build_names(rows, args.work)
    pack_names.write_names(names_path, names)
    try:
        out = pack_manifest.add_names(
            published,
            pack_manifest.file_entry(names_path, "all"),
            pack_names.NAMES_CREDITS,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    pack_manifest.write_manifest(os.path.join(args.out, "manifest.json"), out)
    share = pack_names.coverage(names, len(rows))
    print(f"wrote {names_path}: {os.path.getsize(names_path)} bytes, {len(names)} of {len(rows)} candidates")
    for locale, value in sorted(share.items()):
        print(f"  {locale}: {value:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

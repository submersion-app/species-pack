#!/usr/bin/env python3
"""The cloud model benchmark's photos: which test photos it compares on,
the fingerprint of each so a later run can tell a changed or missing photo,
and each photo's real media type.

Standard library only.
"""

import csv
import hashlib
import os

PHOTO_HASHES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata", "photo_hashes.csv")
TRIAL_SEED = "bench-2026-12"

_MAGIC = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


def photo_key(row):
    """The photo's key, which is also its file name less `.jpg`, as
    score.py names the files."""
    return f"{row['source']}_{row['id']}"


def photo_path(photo_dir, row):
    return os.path.join(photo_dir, photo_key(row) + ".jpg")


def media_type(data):
    """The media type the bytes really are; every photo is saved as `.jpg`,
    but not every one is a JPEG."""
    for magic, kind in _MAGIC:
        if data.startswith(magic):
            return kind
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("not a JPEG, PNG, GIF or WebP image")


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _fingerprint(path):
    data = _read(path)
    return hashlib.sha256(data).hexdigest(), len(data)


def write_hashes(rows, photo_dir, path):
    """Writes the fingerprint of every row's photo that exists, sorted by
    key; returns how many were written."""
    entries = {}
    for r in rows:
        p = photo_path(photo_dir, r)
        if os.path.exists(p):
            entries[photo_key(r)] = _fingerprint(p)
    with open(path + ".part", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "sha256", "bytes"])
        for key in sorted(entries):
            w.writerow([key, *entries[key]])
    os.replace(path + ".part", path)
    return len(entries)


def read_hashes(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["key"]: (r["sha256"], int(r["bytes"])) for r in csv.DictReader(f)}


def check_photos(rows, photo_dir, hashes):
    """The rows whose photo is there, unchanged and an image a model can
    read, and the problems of the rest by photo key: `missing`, `changed`,
    `unrecorded` (never fingerprinted, so a change could not be seen) or
    `unsupported` (not a JPEG, PNG, GIF or WebP)."""
    usable, problems = [], {}
    for r in rows:
        key, p = photo_key(r), photo_path(photo_dir, r)
        if not os.path.exists(p):
            problems[key] = "missing"
            continue
        if key not in hashes:
            problems[key] = "unrecorded"
            continue
        data = _read(p)
        if hashlib.sha256(data).hexdigest() != hashes[key][0]:
            problems[key] = "changed"
            continue
        try:
            media_type(data)
        except ValueError:
            problems[key] = "unsupported"
            continue
        usable.append(r)
    return usable, problems


def compared_rows(rows, per_photo):
    """The photos both sides are scored on: iNaturalist, underwater, the
    natural sample, and held out from the pack's bars."""
    return [
        r
        for r in rows
        if r["source"] == "inaturalist"
        and r["underwater"] == "yes"
        and r["sample"] == "natural"
        and per_photo.get(r["id"], {}).get("held_out")
    ]


def trial_subset(rows, n, seed=TRIAL_SEED):
    """`n` rows for a cheap trial, the same every time: groups taken in
    turn, largest first, each group's rows in the order of their seeded
    hash."""
    by_group = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    for g in by_group.values():
        g.sort(key=lambda r: hashlib.sha256((seed + r["id"]).encode("utf-8")).hexdigest())
    order = sorted(by_group, key=lambda g: (-len(by_group[g]), g))
    queues = {g: list(by_group[g]) for g in order}
    chosen = []
    while len(chosen) < n and any(queues.values()):
        for g in order:
            if queues[g] and len(chosen) < n:
                chosen.append(queues[g].pop(0))
    return chosen

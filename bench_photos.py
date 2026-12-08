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
# The largest photo a model is sent: the Claude API takes images of at most
# 5 MB, and a photo is sent base64-encoded, a third larger. One test photo
# is a 10 MB animated GIF every model refused.
MAX_IMAGE_BYTES = 3_750_000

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


def complete(data, kind):
    """Whether an image of media type `kind` reaches its proper end, so a
    photo cut off while downloading is left out rather than sent and
    refused on every run: a JPEG's end-of-image marker, a PNG's IEND
    chunk, a GIF's trailer, a WebP's full RIFF length."""
    if kind == "image/jpeg":
        return len(data) > 4 and b"\xff\xd9" in data[-1024:]
    if kind == "image/png":
        return b"IEND\xaeB`\x82" in data[-64:]
    if kind == "image/gif":
        return data.rstrip(b"\x00").endswith(b";")
    if kind == "image/webp":
        return len(data) >= 12 and int.from_bytes(data[4:8], "little") + 8 <= len(data)
    return False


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
    `unrecorded` (never fingerprinted, so a change could not be seen),
    `unreadable` (the file cannot be opened), `unsupported` (not a JPEG,
    PNG, GIF or WebP), `corrupt` (cut off before its end) or `too large`
    (over MAX_IMAGE_BYTES, more than a model takes)."""
    usable, problems = [], {}
    for r in rows:
        key, p = photo_key(r), photo_path(photo_dir, r)
        if not os.path.exists(p):
            problems[key] = "missing"
            continue
        if key not in hashes:
            problems[key] = "unrecorded"
            continue
        try:
            data = _read(p)
        except OSError:
            problems[key] = "unreadable"
            continue
        if hashlib.sha256(data).hexdigest() != hashes[key][0]:
            problems[key] = "changed"
            continue
        try:
            kind = media_type(data)
        except ValueError:
            problems[key] = "unsupported"
            continue
        if not complete(data, kind):
            problems[key] = "corrupt"
            continue
        if len(data) > MAX_IMAGE_BYTES:
            problems[key] = "too large"
            continue
        usable.append(r)
    return usable, problems


def _comparable(r):
    return r["source"] == "inaturalist" and r["underwater"] == "yes" and r["sample"] == "natural"


def unscored_rows(rows, per_photo):
    """The ids of comparable rows score.py has no entry for: its
    per_photo.json is incomplete or older than the test set, and the
    held-out set cannot be told."""
    return sorted(r["id"] for r in rows if _comparable(r) and r["id"] not in per_photo)


def compared_rows(rows, per_photo):
    """The photos both sides are scored on: iNaturalist, underwater, the
    natural sample, and held out from the pack's bars."""
    return [r for r in rows if _comparable(r) and per_photo.get(r["id"], {}).get("held_out")]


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

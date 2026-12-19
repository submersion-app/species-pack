#!/usr/bin/env python3
"""The rules choosing the diver test set: which Commons files qualify, which
are chosen, and which moments of a video become frames. Standard library
only, so its test runs in CI without the model tooling."""

import hashlib
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import testset  # noqa: E402

SEED = "divers-2026-12"
PHOTO_TARGET = 300
FRAME_TARGET = 300
FRAME_STEP_S = 2.0
MAX_FRAMES_PER_VIDEO = 10
OWN_TARGET = 200
OWN_PER_VIDEO = 5

# The columns of testdata/people/public.csv: one row per photo or frame,
# with its credit.
PUBLIC_FIELDS = ("id", "kind", "title", "author", "licence", "page_url", "file_url", "frame_s")


def chosen(ids, n):
    """The first `n` of `ids` ordered by the SHA-256 of SEED and the id: the
    same choice whatever order the ids arrive in."""
    return sorted(ids, key=lambda i: hashlib.sha256((SEED + i).encode()).hexdigest())[:n]


# How Commons writes that a file's author is not known: its {{Unknown}}
# template and the API's own placeholder. None of them can be credited.
_UNKNOWN_AUTHORS = ("unknown", "unknown author", "author unknown")


def _no_author(author):
    """True when `author` names nobody, ignoring case and any "--from ..."
    tail (such as "Unknown--from Library of Congress")."""
    name = re.split(r"\s*-{2,}\s*", author.strip().lower())[0]
    return name.startswith("no machine-readable author") or name in _UNKNOWN_AUTHORS


def commons_entry(page, kinds):
    """A Commons API page (with imageinfo url, mime and extmetadata) as a
    test set entry, or None when its licence is not open, its mime is not
    one of `kinds`, or it has no file."""
    info = (page.get("imageinfo") or [{}])[0]
    meta = info.get("extmetadata") or {}
    licence = testset.commons_licence((meta.get("LicenseShortName") or {}).get("value", ""))
    if licence is None or info.get("mime") not in kinds or not info.get("url"):
        return None
    author = " ".join(re.sub(r"<[^>]+>", " ", (meta.get("Artist") or {}).get("value", "")).split())
    if _no_author(author):
        author = ""
    # CC BY and CC BY-SA oblige a credit to the author: without one the file
    # cannot be credited as its licence asks.
    if not author and licence in ("cc-by", "cc-by-sa"):
        return None
    return {
        "id": str(page["pageid"]),
        "title": page["title"],
        "author": author or "Unknown author",
        "licence": licence,
        "page_url": info.get("descriptionurl", ""),
        "file_url": info.get("thumburl") or info["url"],
        "mime": info["mime"],
    }


def _readable(duration_s):
    return duration_s is not None and isinstance(duration_s, (int, float)) and math.isfinite(duration_s) and duration_s > 0


def frame_times(duration_s, step, cap):
    """A frame every `step` seconds from the start while before the end;
    when that is more than `cap`, `cap` of them evenly spread. An unreadable
    duration, or a clip shorter than one step, gives none."""
    if not _readable(duration_s) or duration_s < step:
        return []
    times = [i * step for i in range(int(math.ceil(duration_s / step))) if i * step < duration_s]
    if len(times) <= cap:
        return times
    picks = sorted({round(k * (len(times) - 1) / (cap - 1)) for k in range(cap)}) if cap > 1 else [0]
    return [times[i] for i in picks]


def own_times(duration_s, per_video):
    """`per_video` moments evenly spread between a twentieth of the way in
    and a twentieth from the end, where a clip is least often the deck or
    the camera being switched off."""
    if not _readable(duration_s) or per_video < 1:
        return []
    if per_video == 1:
        return [round(duration_s / 2, 3)]
    return [round(duration_s * (0.05 + 0.9 * k / (per_video - 1)), 3) for k in range(per_video)]

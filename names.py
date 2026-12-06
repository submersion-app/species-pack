#!/usr/bin/env python3
"""Common names in the app's languages for the pack's candidates outside
the built-in catalogue (submersion issue #5448), written as `names.json`:

    {"<gbifKey>": {"de": "...", "fr": "..."}}

English stays in `candidates.json`; catalogue species take their names from
the app's own translations, so neither is repeated here. The file is not
one of the naming files (manifest.CONTENT_FILES): it never changes how a
crop is named, so the measured bars keep applying.

Sources: GBIF's vernacular names, supplemented by iNaturalist. One name per
language, picked by `pick_name`. Network access is only in the `fetch_*`
functions; names_test.py tests the rest with stubs.
"""

import hashlib
import json
import os
import sys
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import candidates  # noqa: E402

INAT_API = "https://api.inaturalist.org/v1"

# App locale: (GBIF ISO 639-3 codes, iNaturalist locales in preference
# order). iNaturalist's plain `zh` is Traditional Chinese; the app's
# Chinese is Simplified, so only `zh-CN` is read for it.
LOCALES = {
    "ar": (("ara",), ("ar",)),
    "de": (("deu", "ger"), ("de",)),
    "es": (("spa",), ("es", "es-MX")),
    "fr": (("fra", "fre"), ("fr",)),
    "he": (("heb",), ("he", "iw")),
    "hu": (("hun",), ("hu",)),
    "it": (("ita",), ("it",)),
    "ja": (("jpn",), ("ja",)),
    "nl": (("nld", "dut"), ("nl",)),
    "pt": (("por",), ("pt", "pt-BR")),
    "zh": (("zho", "chi"), ("zh-CN",)),
}

# The sources of names.json, credited in every pack that carries it.
NAMES_CREDITS = [
    {
        "name": "GBIF vernacular names",
        "licence": "Each name keeps the licence of the checklist it comes from",
        "text": (
            "GBIF.org. Common names in other languages, gathered by GBIF from "
            "checklists such as the Catalogue of Life and WoRMS."
        ),
    },
    {
        "name": "iNaturalist common names",
        "licence": "iNaturalist's terms of use",
        "text": "iNaturalist.org. Common names curated by the iNaturalist community.",
    },
]

_WORMS = "World Register of Marine Species"
_COL = "Catalogue of Life"

# iNaturalist asks for no more than about one request a second.
_INAT_INTERVAL = 1.0
_last_inat = [0.0]


def normalise(name):
    """The first name of a comma list, trimmed, its first letter upper-cased
    (as the English name is built); empty when nothing is left."""
    first = (name or "").split(",")[0].strip()
    return first[:1].upper() + first[1:] if first else ""


def _source_rank(source):
    source = source or ""
    if _WORMS in source:
        return 0
    if _COL in source:
        return 1
    return 2


def pick_name(gbif, inat_preferred):
    """One name from `gbif`, GBIF's vernacular names in one language
    (`vernacularName`, `source`), and iNaturalist's preferred name in that
    language: iNaturalist's when GBIF lists it too; else the name the most
    GBIF datasets list, ties to WoRMS, then Catalogue of Life, then the
    alphabet; else iNaturalist's alone. None when there is no name."""
    sources = {}
    spelled = {}
    for entry in gbif:
        name = normalise(entry.get("vernacularName"))
        if not name:
            continue
        key = name.casefold()
        spelled.setdefault(key, name)
        sources.setdefault(key, set()).add(entry.get("source") or "")
    preferred = normalise(inat_preferred)
    if preferred and preferred.casefold() in spelled:
        return spelled[preferred.casefold()]
    if spelled:
        best = min(
            spelled,
            key=lambda k: (-len(sources[k]), min(_source_rank(s) for s in sources[k]), spelled[k]),
        )
        return spelled[best]
    return preferred or None


def _inat_preferred(inat_names, locales, same=frozenset()):
    for locale in locales:
        valid = [
            n
            for n in inat_names
            if n.get("locale") == locale
            and n.get("is_valid", True)
            and n.get("name")
            and normalise(n["name"]).casefold() not in same
        ]
        if valid:
            return min(valid, key=lambda n: n.get("position", 0))["name"]
    return None


def names_for(candidate, gbif_results, inat_names):
    """`candidate`'s names by app locale, without English, and without a
    name that is only its English or scientific name again."""
    same = {
        (candidate.get("commonName") or "").casefold(),
        (candidate.get("scientificName") or "").casefold(),
    }
    out = {}
    # Left out before choosing, so an English or scientific duplicate that
    # many sources list never wins and leaves the language with no name.
    for locale, (gbif_codes, inat_locales) in LOCALES.items():
        listed = [
            r
            for r in gbif_results
            if r.get("language") in gbif_codes
            and normalise(r.get("vernacularName")).casefold() not in same
        ]
        name = pick_name(listed, _inat_preferred(inat_names, inat_locales, same))
        if name:
            out[locale] = name
    return out


def fetch_gbif_vernacular(key, work):
    """Every GBIF vernacular name of species `key`, page after page until
    GBIF reports the last. Cached apart from candidates.fetch_species's
    copies, which hold only the first 100; the first page keeps its own
    name (`<key>.json`), later ones add their offset."""
    results = []
    offset = 0
    while True:
        query = f"limit=1000&offset={offset}" if offset else "limit=1000"
        name = f"{key}-{offset}.json" if offset else f"{key}.json"
        data = candidates._get_json(
            f"{candidates.API}/species/{key}/vernacularNames?{query}",
            os.path.join(work, "vernacular-all", name),
        )
        page = data.get("results", [])
        results.extend(page)
        # An empty page that claims more would loop for ever: stop there.
        if data.get("endOfRecords", True) or not page:
            return results
        offset += len(page)


def fetch_inat_names(scientific_name, work):
    """iNaturalist's names of the species named exactly `scientific_name`
    (case ignored), or [] when it has none."""
    digest = hashlib.sha1(scientific_name.encode("utf-8")).hexdigest()
    cache = os.path.join(work, "inat", f"{digest}.json")
    if not os.path.exists(cache):
        wait = _INAT_INTERVAL - (time.monotonic() - _last_inat[0])
        if wait > 0:
            time.sleep(wait)
        _last_inat[0] = time.monotonic()
    query = urllib.parse.urlencode(
        {"q": scientific_name, "rank": "species", "all_names": "true", "per_page": 10}
    )
    data = candidates._get_json(f"{INAT_API}/taxa?{query}", cache)
    wanted = scientific_name.casefold()
    for taxon in data.get("results", []):
        if taxon.get("rank") == "species" and (taxon.get("name") or "").casefold() == wanted:
            return taxon.get("names") or []
    return []


def build_names(rows, work):
    """`names.json`'s content for the candidate `rows`: each row outside the
    catalogue that has a name in any app language but English."""
    out = {}
    pending = [r for r in rows if not r.get("catalogId")]
    for i, row in enumerate(pending, 1):
        found = names_for(
            row,
            fetch_gbif_vernacular(row["gbifKey"], work),
            fetch_inat_names(row["scientificName"], work),
        )
        if found:
            out[str(row["gbifKey"])] = found
        if i % 500 == 0:
            print(f"names: {i} of {len(pending)}", flush=True)
    return out


def write_names(path, names):
    """Writes `names` with sorted keys, so the same names give the same
    bytes and digest."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(names, fh, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def coverage(names, total):
    """Share of `total` candidates with a name, per locale."""
    counts = {locale: 0 for locale in LOCALES}
    for entry in names.values():
        for locale in entry:
            counts[locale] += 1
    return {locale: counts[locale] / total if total else 0.0 for locale in LOCALES}

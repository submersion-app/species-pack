#!/usr/bin/env python3
"""Grades a model's species answer for the cloud model benchmark, through
GBIF: the answer and the test photo's label are both resolved to their
accepted species, so a synonym of the right species is right, and the
genus is compared too.

GBIF's answers are cached in a committed file, so a rerun grades exactly as
before even after GBIF's taxonomy changes. A change to how answers are
graded bumps GRADING_VERSION, which starts a new series in the history.

Standard library only.
"""

import json
import os
import re
import sys
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import testset  # noqa: E402

GRADING_VERSION = 1
GBIF = "https://api.gbif.org/v1"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmarks", "gbif_cache.json")


def default_fetch(url):
    """GBIF's JSON reply, with fetch_testset's retries and user agent;
    raises when GBIF cannot be reached."""
    import fetch_testset

    return fetch_testset._get(url)


def clean_name(name):
    """The name without authorship in parentheses and extra spaces."""
    return re.sub(r"\s+", " ", re.sub(r"\(.*?\)", "", name or "")).strip()


class Grader:
    def __init__(self, cache_path=CACHE, fetch=default_fetch):
        self.cache_path = cache_path
        self.fetch = fetch
        self.cache = {}
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                self.cache = json.load(f)

    def truth(self, gbif_key):
        """The label's accepted species key and genus key."""
        k = f"key:{gbif_key}"
        if k not in self.cache:
            u = self.fetch(f"{GBIF}/species/{gbif_key}")
            if u.get("acceptedKey") and u.get("acceptedKey") != u.get("key"):
                u = self.fetch(f"{GBIF}/species/{u['acceptedKey']}")
            self.cache[k] = [u.get("speciesKey") or u.get("key"), u.get("genusKey")]
        return tuple(self.cache[k])

    def answer(self, name):
        """The accepted species key and genus key GBIF matches `name` to,
        each None where it matches none."""
        clean = clean_name(name)
        k = f"name:{clean.lower()}"
        if k not in self.cache:
            m = self.fetch(f"{GBIF}/species/match?" + urllib.parse.urlencode({"name": clean}))
            genus = None if m.get("matchType") in (None, "NONE") else m.get("genusKey")
            self.cache[k] = [testset.accepted_key(m), genus]
        return tuple(self.cache[k])

    def grade(self, gbif_key, said):
        """(species right, genus right) for answer `said` to a photo
        labelled `gbif_key`; no answer is wrong on both."""
        if not clean_name(said):
            return (False, False)
        truth_species, truth_genus = self.truth(gbif_key)
        said_species, said_genus = self.answer(said)
        species_ok = said_species is not None and said_species == truth_species
        genus_ok = species_ok or (said_genus is not None and said_genus == truth_genus)
        return (species_ok, genus_ok)

    def save(self):
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        with open(self.cache_path + ".part", "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=1, sort_keys=True)
            f.write("\n")
        os.replace(self.cache_path + ".part", self.cache_path)

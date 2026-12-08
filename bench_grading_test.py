#!/usr/bin/env python3
"""Unit tests for bench_grading.py: grading a model's species answer
through GBIF, with a cache that a rerun grades from."""

import importlib.util
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_spec = importlib.util.spec_from_file_location("bench_grading", os.path.join(_HERE, "bench_grading.py"))
bench_grading = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_grading)

LABEL = {"key": 100, "speciesKey": 100, "genusKey": 10, "rank": "SPECIES"}
SYNONYM_LABEL = {"key": 200, "acceptedKey": 100, "speciesKey": 200, "genusKey": 11, "rank": "SPECIES"}
REPLIES = {
    "/species/100": LABEL,
    "/species/200": SYNONYM_LABEL,
    "name=Oldname+x": {
        "matchType": "EXACT",
        "rank": "SPECIES",
        "status": "SYNONYM",
        "usageKey": 555,
        "acceptedUsageKey": 100,
        "speciesKey": 100,
        "genusKey": 10,
    },
    "name=Thalassoma+other": {"matchType": "EXACT", "rank": "SPECIES", "status": "ACCEPTED", "usageKey": 101, "speciesKey": 101, "genusKey": 10},
    "name=Made+up": {"matchType": "NONE"},
    "name=Thalassoma": {"matchType": "EXACT", "rank": "GENUS", "usageKey": 10, "genusKey": 10},
}


class FakeFetch:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def __call__(self, url):
        self.calls.append(url)
        if self.fail_on and self.fail_on in url:
            raise OSError("network down")
        for part, reply in REPLIES.items():
            if url.endswith(part) or (part.startswith("name=") and part in url):
                return reply
        raise AssertionError(f"unexpected url {url}")


class GraderTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.cache = os.path.join(self.dir.name, "gbif_cache.json")

    def tearDown(self):
        self.dir.cleanup()

    def grader(self, fetch=None):
        return bench_grading.Grader(self.cache, fetch=fetch or FakeFetch())

    def test_a_synonym_of_the_label_is_right(self):
        self.assertEqual(self.grader().grade("100", "Oldname x"), (True, True))

    def test_the_label_itself_is_resolved_to_its_accepted_species(self):
        self.assertEqual(self.grader().truth("200"), (100, 10))

    def test_a_wrong_species_in_the_right_genus_is_genus_only(self):
        self.assertEqual(self.grader().grade("100", "Thalassoma other"), (False, True))

    def test_a_genus_alone_is_genus_only(self):
        self.assertEqual(self.grader().grade("100", "Thalassoma"), (False, True))

    def test_a_name_gbif_does_not_know_is_wrong(self):
        self.assertEqual(self.grader().grade("100", "Made up"), (False, False))

    def test_no_answer_is_wrong_without_asking_gbif(self):
        fetch = FakeFetch()
        self.assertEqual(self.grader(fetch).grade("100", None), (False, False))
        self.assertEqual(self.grader(fetch).grade("100", "  "), (False, False))
        self.assertEqual(fetch.calls, [])

    def test_parentheses_and_spacing_do_not_change_the_lookup(self):
        fetch = FakeFetch()
        g = self.grader(fetch)
        g.answer("Oldname  x (Smith, 1890)")
        g.answer("oldname x")
        self.assertEqual(len(fetch.calls), 1)

    def test_a_saved_cache_grades_again_without_asking_gbif(self):
        g = self.grader()
        g.grade("100", "Oldname x")
        g.save()
        fetch = FakeFetch()
        self.assertEqual(self.grader(fetch).grade("100", "Oldname x"), (True, True))
        self.assertEqual(fetch.calls, [])

    def test_a_network_failure_raises_and_keeps_what_was_graded(self):
        g = self.grader(FakeFetch(fail_on="Made+up"))
        g.grade("100", "Oldname x")
        with self.assertRaises(OSError):
            g.grade("100", "Made up")
        g.save()
        fetch = FakeFetch()
        self.grader(fetch).grade("100", "Oldname x")
        self.assertEqual(fetch.calls, [])


if __name__ == "__main__":
    unittest.main()

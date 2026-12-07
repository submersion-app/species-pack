#!/usr/bin/env python3
"""Unit tests for names.py (GBIF and iNaturalist replaced by stubs)."""

import importlib.util
import json
import os
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


names = _load("names")

WORMS = "World Register of Marine Species"
COL = "Catalogue of Life"


def gbif(*pairs):
    return [{"vernacularName": n, "source": s} for n, s in pairs]


class PickNameTests(unittest.TestCase):
    def test_inat_preferred_wins_when_gbif_lists_it(self):
        listed = gbif(("Glasgrundel", "A"), ("Riffgrundel", "B"), ("Riffgrundel", "C"))
        self.assertEqual(names.pick_name(listed, "glasgrundel"), "Glasgrundel")

    def test_most_datasets_win_without_inat_match(self):
        listed = gbif(("Glasgrundel", "A"), ("Riffgrundel", "B"), ("Riffgrundel", "C"))
        self.assertEqual(names.pick_name(listed, "Other"), "Riffgrundel")
        self.assertEqual(names.pick_name(listed, None), "Riffgrundel")

    def test_same_dataset_twice_counts_once(self):
        listed = gbif(("Glassgrundel", "A"), ("Glassgrundel", "A"), ("Glasgrundel", "B"), ("Glasgrundel", "C"))
        self.assertEqual(names.pick_name(listed, None), "Glasgrundel")

    def test_tie_goes_to_worms_then_col_then_alphabet(self):
        self.assertEqual(names.pick_name(gbif(("Zebra", WORMS), ("Alpha", COL)), None), "Zebra")
        self.assertEqual(names.pick_name(gbif(("Zebra", COL), ("Alpha", "EUNIS")), None), "Zebra")
        self.assertEqual(names.pick_name(gbif(("Zebra", "EUNIS"), ("Alpha", "IUCN")), None), "Alpha")

    def test_a_name_takes_its_best_source(self):
        listed = gbif(("Zebra", "EUNIS"), ("Zebra", WORMS), ("Alpha", COL), ("Alpha", "IUCN"))
        self.assertEqual(names.pick_name(listed, None), "Zebra")

    def test_inat_alone_when_gbif_has_none(self):
        self.assertEqual(names.pick_name([], "Glasgrundel"), "Glasgrundel")
        self.assertIsNone(names.pick_name([], None))
        self.assertIsNone(names.pick_name(gbif(("  ", "A")), ""))


class NormaliseTests(unittest.TestCase):
    def test_normalise(self):
        self.assertEqual(names.normalise("glass goby, clear goby"), "Glass goby")
        self.assertEqual(names.normalise("  "), "")
        self.assertEqual(names.normalise(None), "")
        self.assertEqual(names.normalise("Bernard-l'ermite"), "Bernard-l'ermite")


def inat(name, locale, position, valid=True):
    return {"name": name, "locale": locale, "position": position, "is_valid": valid}


CANDIDATE = {"gbifKey": 1, "scientificName": "Dardanus lagopodes", "commonName": "Dark Knee Hermit Crab"}


class NamesForTests(unittest.TestCase):
    def test_reads_each_locale(self):
        results = [
            {"vernacularName": "Schwarzaugen-Dardanus", "language": "deu", "source": COL},
            {"vernacularName": "Bernard-l'ermite des récifs", "language": "fra", "source": COL},
            {"vernacularName": "Dark Knee Hermit Crab", "language": "eng", "source": COL},
        ]
        got = names.names_for(CANDIDATE, results, [inat("オイランヤドカリ", "ja", 2)])
        self.assertEqual(
            got,
            {"de": "Schwarzaugen-Dardanus", "fr": "Bernard-l'ermite des récifs", "ja": "オイランヤドカリ"},
        )

    def test_drops_english_and_scientific_duplicates(self):
        results = [
            {"vernacularName": "dark knee hermit crab", "language": "deu", "source": COL},
            {"vernacularName": "Dardanus lagopodes", "language": "fra", "source": COL},
        ]
        got = names.names_for(CANDIDATE, results, [inat("Hare Hermit Crab", "en", 0)])
        self.assertEqual(got, {})

    def test_an_english_duplicate_never_hides_a_real_name(self):
        results = [
            {"vernacularName": "Dark Knee Hermit Crab", "language": "fra", "source": COL},
            {"vernacularName": "Dark Knee Hermit Crab", "language": "fra", "source": WORMS},
            {"vernacularName": "Pagure lièvre", "language": "fra", "source": "EUNIS"},
        ]
        got = names.names_for(
            CANDIDATE, results, [inat("Dark Knee Hermit Crab", "fr", 0), inat("Bernard", "fr", 3)]
        )
        self.assertEqual(got, {"fr": "Pagure lièvre"})

    def test_inat_preferred_skips_an_english_duplicate(self):
        got = names.names_for(CANDIDATE, [], [inat("Dark Knee Hermit Crab", "fr", 0), inat("Bernard", "fr", 3)])
        self.assertEqual(got, {"fr": "Bernard"})

    def test_inat_preferred_is_its_lowest_valid_position(self):
        got = names.names_for(
            CANDIDATE,
            [],
            [inat("Pagure lièvre", "fr", 5), inat("Bernard", "fr", 4), inat("Faux", "fr", 1, valid=False)],
        )
        self.assertEqual(got, {"fr": "Bernard"})

    def test_zh_takes_simplified_from_inat(self):
        got = names.names_for(CANDIDATE, [], [inat("毛足真寄居蟹", "zh", 7), inat("兔足真寄居蟹", "zh-CN", 8)])
        self.assertEqual(got, {"zh": "兔足真寄居蟹"})

    def test_every_app_locale_but_english_is_known(self):
        self.assertEqual(
            sorted(names.LOCALES),
            ["ar", "de", "es", "fr", "he", "hu", "it", "ja", "nl", "pt", "zh"],
        )


class BuildNamesTests(unittest.TestCase):
    def test_skips_catalogue_rows_and_empty_entries(self):
        rows = [
            {"gbifKey": 1, "scientificName": "A a", "commonName": "A"},
            {"gbifKey": 2, "scientificName": "B b", "commonName": "B", "catalogId": "sp_b"},
            {"gbifKey": 3, "scientificName": "C c", "commonName": "C"},
        ]
        gbif_by_key = {1: [{"vernacularName": "Ah", "language": "deu", "source": COL}], 3: []}
        with mock.patch.object(names, "fetch_gbif_vernacular", side_effect=lambda k, w: gbif_by_key[k]), \
                mock.patch.object(names, "fetch_inat_names", return_value=[]) as inat_fetch:
            got = names.build_names(rows, "work")
        self.assertEqual(got, {"1": {"de": "Ah"}})
        self.assertEqual([c.args[0] for c in inat_fetch.call_args_list], ["A a", "C c"])

    def test_write_names_is_stable(self):
        data = {"20": {"fr": "Été", "de": "B"}, "3": {"de": "A"}}
        with tempfile.TemporaryDirectory() as tmp:
            a, b = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
            names.write_names(a, data)
            names.write_names(b, dict(reversed(list(data.items()))))
            with open(a, "rb") as fa, open(b, "rb") as fb:
                first, second = fa.read(), fb.read()
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), data)
        self.assertIn("Été".encode(), first)


class FetchGbifTests(unittest.TestCase):
    def test_follows_every_page(self):
        pages = {
            0: {"results": [{"vernacularName": "A", "language": "deu"}], "endOfRecords": False},
            1: {"results": [{"vernacularName": "B", "language": "fra"}], "endOfRecords": True},
        }
        calls = []

        def get(url, cache):
            offset = int(url.split("offset=")[1]) if "offset=" in url else 0
            calls.append((offset, os.path.basename(cache)))
            return pages[0 if offset == 0 else 1]

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(names.candidates, "_get_json", side_effect=get):
            got = names.fetch_gbif_vernacular(7, tmp)
        self.assertEqual([r["vernacularName"] for r in got], ["A", "B"])
        self.assertEqual(calls, [(0, "7.json"), (1, "7-1.json")])

    def test_one_page_is_one_request(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            names.candidates, "_get_json", return_value={"results": [], "endOfRecords": True}
        ) as get:
            self.assertEqual(names.fetch_gbif_vernacular(7, tmp), [])
        self.assertEqual(get.call_count, 1)


class FetchInatTests(unittest.TestCase):
    def test_takes_the_exact_species_only(self):
        payload = {
            "results": [
                {"name": "Dardanus lagopodes x", "rank": "species", "names": [inat("No", "de", 0)]},
                {"name": "dardanus lagopodes", "rank": "species", "names": [inat("Yes", "de", 0)]},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(names.candidates, "_get_json", return_value=payload) as get:
            got = names.fetch_inat_names("Dardanus lagopodes", tmp)
        self.assertEqual(got, [inat("Yes", "de", 0)])
        self.assertIn("all_names=true", get.call_args.args[0])

    def test_no_match_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(names.candidates, "_get_json", return_value={"results": []}):
            self.assertEqual(names.fetch_inat_names("Nope nope", tmp), [])


if __name__ == "__main__":
    unittest.main()

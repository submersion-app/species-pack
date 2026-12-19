#!/usr/bin/env python3
"""Unit tests for people_testset.py: the rules choosing the diver test set."""

import importlib.util
import os
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


people_testset = _load("people_testset")


def _page(*, licence, mime, artist="<a href='x'>A. Diver</a>", url="https://upload.example/f.jpg"):
    info = {"mime": mime, "descriptionurl": "https://commons.example/File:F.jpg"}
    if url:
        info["url"] = url
    return {
        "pageid": 7,
        "title": "File:F.jpg",
        "imageinfo": [
            {**info, "extmetadata": {"LicenseShortName": {"value": licence}, "Artist": {"value": artist}}}
        ],
    }


class ChoiceTests(unittest.TestCase):
    def test_choice_is_stable_and_seeded(self):
        ids = [str(i) for i in range(50)]
        self.assertEqual(people_testset.chosen(ids, 10), people_testset.chosen(list(reversed(ids)), 10))
        self.assertEqual(len(people_testset.chosen(ids, 100)), 50)


class CommonsEntryTests(unittest.TestCase):
    def test_non_open_licences_are_dropped(self):
        page = _page(licence="CC BY-NC 4.0", mime="image/jpeg")
        self.assertIsNone(people_testset.commons_entry(page, ("image/jpeg",)))
        self.assertIsNotNone(people_testset.commons_entry(_page(licence="CC BY-SA 4.0", mime="image/jpeg"), ("image/jpeg",)))

    def test_other_kinds_and_missing_files_are_dropped(self):
        self.assertIsNone(people_testset.commons_entry(_page(licence="CC0", mime="image/png"), ("image/jpeg",)))
        self.assertIsNone(people_testset.commons_entry(_page(licence="CC0", mime="image/jpeg", url=""), ("image/jpeg",)))

    def test_entry_carries_the_credit(self):
        e = people_testset.commons_entry(_page(licence="CC BY 4.0", mime="image/jpeg"), ("image/jpeg",))
        self.assertEqual((e["id"], e["author"], e["licence"]), ("7", "A. Diver", "cc-by"))
        self.assertEqual(e["page_url"], "https://commons.example/File:F.jpg")

    def test_an_author_over_several_lines_is_one_line(self):
        e = people_testset.commons_entry(
            _page(licence="CC0", mime="image/jpeg", artist="<p>A.\n  Diver</p>\n"), ("image/jpeg",)
        )
        self.assertEqual(e["author"], "A. Diver")

    def test_an_attribution_licence_with_no_author_is_dropped(self):
        for artist in ("", "No machine-readable author provided. X assumed."):
            for licence in ("CC BY 4.0", "CC BY-SA 3.0"):
                self.assertIsNone(
                    people_testset.commons_entry(_page(licence=licence, mime="image/jpeg", artist=artist), ("image/jpeg",))
                )

    def test_an_author_written_as_unknown_is_no_author(self):
        for artist in ("Unknown author", "<span>Unknown</span> author", "author unknown", "Unknown",
                       "Unknown--from Library of Congress", "UNKNOWN AUTHOR"):
            self.assertIsNone(
                people_testset.commons_entry(_page(licence="CC BY 4.0", mime="image/jpeg", artist=artist), ("image/jpeg",)),
                artist,
            )
        kept = people_testset.commons_entry(_page(licence="Public domain", mime="image/jpeg", artist="Unknown author"), ("image/jpeg",))
        self.assertEqual(kept["author"], "Unknown author")

    def test_an_unknown_author_is_named_so(self):
        e = people_testset.commons_entry(_page(licence="CC0", mime="image/jpeg", artist=""), ("image/jpeg",))
        self.assertEqual(e["author"], "Unknown author")


class TimesTests(unittest.TestCase):
    def test_frame_times_step_then_spread_to_the_cap(self):
        self.assertEqual(people_testset.frame_times(9.0, 2.0, 10), [0.0, 2.0, 4.0, 6.0, 8.0])
        times = people_testset.frame_times(100.0, 2.0, 10)
        self.assertEqual(len(times), 10)
        self.assertEqual(times[0], 0.0)
        self.assertLess(times[-1], 100.0)

    def test_short_or_unreadable_video_gives_no_times(self):
        self.assertEqual(people_testset.frame_times(None, 2.0, 10), [])
        self.assertEqual(people_testset.frame_times(0.0, 2.0, 10), [])
        self.assertEqual(people_testset.frame_times(1.5, 2.0, 10), [])
        self.assertEqual(people_testset.frame_times(float("nan"), 2.0, 10), [])
        self.assertEqual(people_testset.own_times(None, 5), [])
        self.assertEqual(people_testset.own_times(0.0, 5), [])

    def test_own_times_skip_the_first_and_last_twentieth(self):
        times = people_testset.own_times(100.0, 5)
        self.assertEqual(len(times), 5)
        self.assertGreaterEqual(times[0], 5.0)
        self.assertLessEqual(times[-1], 95.0)
        self.assertEqual(times, sorted(set(times)))


if __name__ == "__main__":
    unittest.main()

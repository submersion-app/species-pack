#!/usr/bin/env python3
"""Unit tests for bench_report.py: one run's report, the history record
each full run commits, and the history page drawn from it."""

import importlib.util
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_spec = importlib.util.spec_from_file_location("bench_report", os.path.join(_HERE, "bench_report.py"))
r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r)
import bench_measures as m  # noqa: E402

PRICE = {"input": 4.0, "output": 20.0, "batch_discount": 0.5}
DASHES = (chr(0x2014), chr(0x2013))


def photo(i, right=True, pack_right=False):
    return m.Photo(
        id=str(i),
        key=f"inaturalist_{i}",
        group="fish",
        region="red-sea",
        created="2025-01-01",
        page_url=f"https://www.inaturalist.org/observations/{i}",
        label="Chromis viridis",
        in_pack=True,
        side=150,
        pack={
            "named": pack_right,
            "confident": False,
            "top1_right": pack_right,
            "top_gbif_key": 7,
            "named_right": pack_right,
            "confident_right": False,
            "confident_wrong": False,
        },
        cloud={
            "said": "Chromis viridis" if right else "Chromis atripectoralis",
            "confidence": 0.9,
            "species_ok": right,
            "genus_ok": True,
            "status": "ok",
            "tokens_in": 1000,
            "tokens_out": 500,
            "batch": True,
        },
    )


PHOTOS = [photo(1), photo(2, right=False), photo(3, pack_right=True)]


def meta(**over):
    base = {
        "date": "2026-12-08",
        "config": "claude:claude-opus-5-5:effort=medium",
        "pack_version": "2026.11.20.0513",
        "pack_setup": "both centreCrop",
        "testset": "abc123",
        "photos_left_out": 2,
        "prompt_version": 1,
        "grading_version": 1,
        "prices": PRICE,
        "batch": True,
    }
    base.update(over)
    return base


def result():
    return {
        "config": "claude:claude-opus-5-5:effort=medium",
        "figures": m.compare_both(PHOTOS, PRICE),
        "breakdowns": {"group": m.breakdown(PHOTOS, lambda p: p.group, PRICE)},
        "leakage": None,
        "lists": m.lists(PHOTOS),
    }


class HistoryTests(unittest.TestCase):
    def test_a_record_carries_every_meta_field_and_the_headline(self):
        record = r.history_record(meta(), m.compare_both(PHOTOS, PRICE))
        for field in meta():
            self.assertIn(field, record)
        self.assertEqual(record["figures"]["all"]["top1_cloud"]["hits"], 2)
        self.assertIn("per_extra_right_list", record["figures"]["all"]["cost"])

    def test_the_headline_keeps_what_reading_the_matched_figures_needs(self):
        f = r.history_record(meta(), m.compare_both(PHOTOS, PRICE))["figures"]["all"]
        for k in ("pack_coverage", "pack_precision"):
            self.assertIn("n", f[k])
        for k in ("matched_coverage", "matched_precision"):
            self.assertEqual(set(f[k]), {"coverage", "precision"})
        for k in ("combined_coverage", "combined_precision", "cloud_precision", "p", "sent", "extra_right"):
            self.assertIn(k, f["second_opinion"])
        self.assertIn("second_opinion_per_trip_list", f["cost"])

    def test_the_history_page_shows_how_many_photos_were_answered(self):
        page = r.render_history([r.history_record(meta(), m.compare_both(PHOTOS, PRICE))])
        self.assertIn("Answered", page)
        self.assertIn("| 3/3 |", page)

    def test_a_prompt_change_starts_a_new_series(self):
        figures = m.compare_both(PHOTOS, PRICE)
        records = [r.history_record(meta(), figures), r.history_record(meta(prompt_version=2, date="2027-01-01"), figures)]
        page = r.render_history(records)
        self.assertEqual(page.count("## Series"), 2)
        self.assertLess(page.index("prompt 2"), page.index("prompt 1"))

    def test_the_same_series_shares_one_table(self):
        figures = m.compare_both(PHOTOS, PRICE)
        page = r.render_history([r.history_record(meta(), figures), r.history_record(meta(date="2027-01-01"), figures)])
        self.assertEqual(page.count("## Series"), 1)

    def test_the_test_set_fingerprint_follows_the_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write("a,b\n1,2\n")
        try:
            first = r.testset_fingerprint(f.name)
            with open(f.name, "a") as g:
                g.write("3,4\n")
            self.assertNotEqual(first, r.testset_fingerprint(f.name))
        finally:
            os.remove(f.name)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.text = r.render_report(meta(limit=None), [result()], everyone_wrong=m.everyone_wrong({"x": PHOTOS}))

    def test_the_report_links_the_inaturalist_pages(self):
        self.assertIn("https://www.inaturalist.org/observations/1", self.text)

    def test_the_report_states_the_photos_left_out(self):
        self.assertIn("2 photos left out", self.text)

    def test_the_report_names_the_pack_and_the_model(self):
        self.assertIn("2026.11.20.0513", self.text)
        self.assertIn("claude:claude-opus-5-5:effort=medium", self.text)

    def test_the_report_shows_the_pack_and_the_achieved_matched_figures(self):
        for heading in (
            "On-device coverage",
            "On-device precision",
            "At on-device coverage: cloud coverage, precision",
            "At on-device precision: cloud coverage, precision",
        ):
            self.assertIn(heading, self.text)

    def test_the_report_shows_the_whole_second_opinion(self):
        for heading in ("Second opinion coverage", "Second opinion precision", "Cloud names' precision", "$ per trip, second opinion"):
            self.assertIn(heading, self.text)

    def test_breakdowns_show_more_than_top1(self):
        self.assertIn(
            "| Group | Photos | Top-1 on-device | Top-1 cloud | On-device coverage, precision | Second opinion coverage, precision | Extra right |",
            self.text,
        )

    def test_a_pipe_or_line_break_in_an_answer_stays_in_its_cell(self):
        entry = {
            "key": "inaturalist_1",
            "page_url": "https://www.inaturalist.org/observations/1",
            "label": "Chromis viridis",
            "group": "fish",
            "pack_said": 7,
            "cloud_said": "Chromis | viridis\nor atripectoralis",
            "confidence": 0.5,
        }
        row = r._photo_list([entry])[2]
        self.assertNotIn("\n", row)
        self.assertEqual(row.count(" | "), 5)
        self.assertIn("Chromis \\| viridis or atripectoralis", row)

    def test_the_report_names_the_on_device_model_it_compares_against(self):
        self.assertIn("On-device model: species pack 2026.11.20.0513, setup both centreCrop", self.text)
        for old in ("Top-1 pack", "Pack coverage", "pack / cloud", "Pack said", "pack wrong"):
            self.assertNotIn(old, self.text)

    def test_the_history_page_says_on_device(self):
        page = r.render_history([r.history_record(meta(), m.compare_both(PHOTOS, PRICE))])
        self.assertIn("| Date | Model | On-device pack | Answered | Top-1 on-device | Top-1 cloud |", page)

    def test_rendered_text_has_no_dashes(self):
        page = r.render_history([r.history_record(meta(), m.compare_both(PHOTOS, PRICE))])
        for text in (self.text, page):
            self.assertFalse(any(d in text for d in DASHES))


if __name__ == "__main__":
    unittest.main()

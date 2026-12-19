#!/usr/bin/env python3
"""Unit tests for people_labels.py: the label files for judged diver boxes."""

import csv
import importlib.util
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


people_labels = _load("people_labels")


def _b(score, *, x=0.1, y=0.1, w=0.2, h=0.4):
    return {"x": x, "y": y, "width": w, "height": h, "score": score}


def _row(image, box, label, *, x=0.1, y=0.1, w=0.2, h=0.4, score=0.5):
    return {"image": image, "box": box, "x": x, "y": y, "w": w, "h": h, "score": score, "label": label}


def _write(rows, fields=None):
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields or people_labels.LABEL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


class BlankRowsTests(unittest.TestCase):
    def test_blank_rows_number_boxes_best_first(self):
        rows = people_labels.blank_rows([{"path": "dir/a.jpg", "people": [_b(0.4), _b(0.9)]}])
        self.assertEqual([r["box"] for r in rows], [0, 1])
        self.assertEqual(rows[0]["score"], 0.9)
        self.assertEqual((rows[0]["image"], rows[0]["w"], rows[0]["label"]), ("a.jpg", 0.2, ""))

    def test_error_lines_and_empty_images_give_no_rows(self):
        rows = people_labels.blank_rows([{"path": "a.jpg", "error": "x"}, {"path": "b.jpg", "people": []}])
        self.assertEqual(rows, [])


class ReadTests(unittest.TestCase):
    def test_unknown_or_missing_label_is_refused(self):
        for bad in ("", "rope"):
            with self.assertRaises(ValueError):
                people_labels.read_labels(_write([_row("a", 0, bad)]))

    def test_duplicate_row_or_missing_image_is_refused(self):
        with self.assertRaises(ValueError):
            people_labels.read_labels(_write([_row("a", 0, "diver"), _row("a", 0, "other")]))
        with self.assertRaises(ValueError):
            people_labels.read_labels(_write([_row("", 0, "diver")]))

    def test_labels_read_by_image_with_numbers(self):
        got = people_labels.read_labels(
            _write([_row("a", 0, "diver", score=0.9), _row("a", 1, "duplicate"), _row("a", 2, "gear")])
        )
        self.assertEqual([r["label"] for r in got["a"]], ["diver", "duplicate", "gear"])
        self.assertEqual(got["a"][0]["score"], 0.9)

    def test_misses_are_counts_per_image(self):
        path = _write([{"image": "a", "misses": "2"}], people_labels.MISS_FIELDS)
        self.assertEqual(people_labels.read_misses(path), {"a": 2})
        for bad in ([{"image": "a", "misses": "-1"}], [{"image": "a", "misses": "1"}, {"image": "a", "misses": "1"}]):
            with self.assertRaises(ValueError):
                people_labels.read_misses(_write(bad, people_labels.MISS_FIELDS))


class CarryTests(unittest.TestCase):
    def test_carry_matches_at_point_seven(self):
        old = [_row("a", 0, "diver", x=0.1, y=0.1, w=0.2, h=0.4)]
        new = [_b(0.8, x=0.11, y=0.1, w=0.2, h=0.4), _b(0.5, x=0.6, y=0.6, w=0.1, h=0.1)]
        self.assertEqual([r["label"] for r in people_labels.carry(old, new)], ["diver", ""])

    def test_carry_takes_the_most_overlapping_label(self):
        old = [_row("a", 0, "diver", x=0.1), _row("a", 1, "other", x=0.12)]
        self.assertEqual(people_labels.carry(old, [_b(0.8, x=0.12)])[0]["label"], "other")


if __name__ == "__main__":
    unittest.main()

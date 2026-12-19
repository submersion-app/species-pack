#!/usr/bin/env python3
"""Unit tests for people_engines.py: reading the diver model's outputs as
the app does, and comparing two engines' boxes."""

import importlib.util
import os
import sys
import tempfile
import unittest

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


people_engines = _load("people_engines")

# Pillow comes with the model tooling, which CI does not install.
HAVE_PIL = importlib.util.find_spec("PIL") is not None


def _b(score, *, x=0.1, y=0.1, w=0.2, h=0.4):
    return {"x": x, "y": y, "w": w, "h": h, "score": score}


def _logit(p):
    return float(np.log(p / (1 - p)))


BLOCK = {"classIndex": 1, "scoreThreshold": 0.3, "suppressIoU": 0.7, "maxBoxes": 2}


class ReadPeopleTests(unittest.TestCase):
    def test_reads_the_person_class_not_the_best(self):
        boxes = np.array([[[0.5, 0.5, 0.2, 0.2]]])
        logits = np.array([[[_logit(0.9), _logit(0.4), 0.0]]])
        got = people_engines.read_people(boxes, logits, BLOCK)
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0]["score"], 0.4, places=5)

    def test_threshold_clamp_suppression_and_cap(self):
        boxes = np.array([[[0.05, 0.5, 0.2, 0.2], [0.06, 0.5, 0.2, 0.2], [0.7, 0.7, 0.1, 0.1], [0.3, 0.3, 0.1, 0.1], [0.5, 0.1, 0.1, 0.1]]])
        scores = [0.9, 0.8, 0.7, 0.6, 0.2]
        logits = np.array([[[0.0, _logit(s)] for s in scores]])
        got = people_engines.read_people(boxes, logits, BLOCK)
        self.assertEqual([round(b["score"], 2) for b in got], [0.9, 0.7])
        self.assertAlmostEqual(got[0]["x"], 0.0)
        self.assertAlmostEqual(got[0]["w"], 0.15)


class ReadTests(unittest.TestCase):
    def _write(self, lines):
        import json
        import tempfile

        fd, path = tempfile.mkstemp(suffix=".jsonl")
        with os.fdopen(fd, "w") as fh:
            fh.write("\n".join(json.dumps(line) for line in lines) + "\n")
        return path

    def test_a_failed_line_is_read_by_one_side_only(self):
        reference = people_engines._read(self._write([{"path": "p", "people": []}]))
        for failed in ({"path": "p", "error": "x"}, {"path": "p", "peopleFailure": "x", "people": []}, {"path": "p"}):
            engine = people_engines._read(self._write([failed]))
            self.assertEqual(people_engines.compare(reference, engine).photos_differing, 1)

    def test_an_image_both_engines_failed_on_differs(self):
        failed = self._write([{"path": "p", "error": "x"}, {"path": "q", "people": []}])
        c = people_engines.compare(people_engines._read(failed), people_engines._read(failed))
        self.assertEqual(c.photos_differing, 1)
        self.assertEqual(c.differing[0][0], "p")


@unittest.skipUnless(HAVE_PIL, "needs Pillow")
class PredrawTests(unittest.TestCase):
    def test_an_image_whose_profile_is_not_rgb_is_drawn(self):
        from PIL import Image, ImageCms

        folder = tempfile.mkdtemp()
        path = os.path.join(folder, "grey.jpg")
        lab = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB")).tobytes()
        Image.new("L", (40, 30), 128).save(path, icc_profile=lab)
        out = people_engines.predraw([path], 16, os.path.join(folder, "out"))
        self.assertEqual(Image.open(out[0]).size, (16, 16))


class CompareTests(unittest.TestCase):
    def test_same_boxes_match(self):
        c = people_engines.compare({"p": [_b(0.8)]}, {"p": [_b(0.79)]})
        self.assertEqual((c.boxes, c.photos_differing), (1, 0))
        self.assertAlmostEqual(c.max_score_diff, 0.01)

    def test_a_missing_box_marks_the_photo(self):
        self.assertEqual(people_engines.compare({"p": [_b(0.8)]}, {"p": []}).photos_differing, 1)

    def test_a_photo_only_one_side_read_differs(self):
        self.assertEqual(people_engines.compare({"p": [_b(0.8)]}, {}).photos_differing, 1)

    def test_a_moved_box_differs(self):
        self.assertEqual(people_engines.compare({"p": [_b(0.8)]}, {"p": [_b(0.8, x=0.2)]}).photos_differing, 1)

    def test_a_box_on_the_threshold_edge_is_counted_apart(self):
        c = people_engines.compare({"p": [_b(0.8), _b(0.31, x=0.6)]}, {"p": [_b(0.8)]}, threshold=0.3)
        self.assertEqual((c.photos_differing, c.edge_boxes), (0, 1))


if __name__ == "__main__":
    unittest.main()

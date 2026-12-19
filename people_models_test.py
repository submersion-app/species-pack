#!/usr/bin/env python3
"""Unit tests for people_models.py: reading the person class and comparing
a converted diver detector with the original. The conversions themselves
need torch and are checked by running the script."""

import importlib.util
import os
import unittest

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


people_models = _load("people_models")


class PersonScoresTests(unittest.TestCase):
    def test_reads_one_class_not_the_best(self):
        logits = np.array([[[0.0, -2.0, 3.0], [0.0, 1.0, -1.0]]])  # [1, 2 queries, 3 classes]
        got = people_models.person_scores(logits, 1)
        np.testing.assert_allclose(got, 1 / (1 + np.exp([2.0, -1.0])))


class ReferenceTests(unittest.TestCase):
    def test_a_clear_person_below_the_fish_floor_still_counts(self):
        self.assertTrue(people_models.has_reference(np.array([0.48, 0.3])))

    def test_noise_alone_is_no_reference(self):
        self.assertFalse(people_models.has_reference(np.array([0.29, 0.1])))
        self.assertFalse(people_models.has_reference(np.array([])))


class ComparePersonTests(unittest.TestCase):
    def test_identical_outputs_have_no_drift_and_full_overlap(self):
        scores = np.array([0.9, 0.2])
        boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.1, 0.1, 0.05, 0.05]])
        drift, overlap = people_models.compare_person(
            np.array([0.9, 0.2]), (153.6, 115.2, 230.4, 268.8), scores, boxes, 384
        )
        self.assertAlmostEqual(drift, 0.0)
        self.assertGreaterEqual(overlap, 0.999)

    def test_a_moved_box_loses_overlap(self):
        scores = np.array([0.9])
        boxes = np.array([[0.7, 0.5, 0.2, 0.4]])
        _, overlap = people_models.compare_person(np.array([0.9]), (153.6, 115.2, 230.4, 268.8), scores, boxes, 384)
        self.assertLess(overlap, 0.9)

    def test_nan_scores_fail_the_check(self):
        with self.assertRaises(SystemExit):
            people_models.check_person_drift(float("nan"), 1.0)

    def test_limits_are_the_fish_detectors(self):
        people_models.check_person_drift(0.05, 0.9)
        with self.assertRaises(SystemExit):
            people_models.check_person_drift(0.051, 0.95)
        with self.assertRaises(SystemExit):
            people_models.check_person_drift(0.0, 0.89)


if __name__ == "__main__":
    unittest.main()

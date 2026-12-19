#!/usr/bin/env python3
"""Unit tests for the pure parts of fetch_people.py."""

import importlib.util
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch_people = _load("fetch_people")


class ListedImagesTests(unittest.TestCase):
    def test_only_images_the_public_list_credits_are_measured(self):
        names = ["1.jpg", "2-0.png", "3.jpg", ".DS_Store"]
        self.assertEqual(fetch_people.listed_images(names, {"1", "2-0"}), ["1.jpg", "2-0.png"])


class FailureTests(unittest.TestCase):
    def test_a_diver_model_failure_stops_the_stage(self):
        with self.assertRaises(SystemExit):
            fetch_people.check_no_people_failure([{"path": "a", "people": []}, {"path": "b", "peopleFailure": "x"}])
        fetch_people.check_no_people_failure([{"path": "a", "people": []}, {"path": "c", "error": "x"}])


if __name__ == "__main__":
    unittest.main()

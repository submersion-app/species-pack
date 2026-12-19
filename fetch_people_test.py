#!/usr/bin/env python3
"""Unit tests for the pure parts of fetch_people.py."""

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


fetch_people = _load("fetch_people")


class ListedImagesTests(unittest.TestCase):
    def test_only_images_the_public_list_credits_are_measured(self):
        names = ["1.jpg", "2-0.png", "3.jpg", ".DS_Store"]
        self.assertEqual(fetch_people.listed_images(names, {"1", "2-0"}), ["1.jpg", "2-0.png"])


    def test_excluded_images_are_not_measured(self):
        names = ["1.jpg", "2-0.png", "3.jpg"]
        self.assertEqual(fetch_people.listed_images(names, {"1", "2-0", "3"}, {"2-0.png"}), ["1.jpg", "3.jpg"])


class PublicRowsTests(unittest.TestCase):
    ROWS = [
        {"id": "9", "kind": "photo", "file_url": "u9", "frame_s": ""},
        {"id": "5-2000", "kind": "frame", "file_url": "v5", "frame_s": "2.000"},
        {"id": "5-0", "kind": "frame", "file_url": "v5", "frame_s": "0.000"},
        {"id": "7-4000", "kind": "frame", "file_url": "v7", "frame_s": "4.000"},
    ]

    def test_frames_are_grouped_by_their_video_in_time_order(self):
        self.assertEqual(
            fetch_people.frames_by_video(self.ROWS),
            {"5": [("5-0", 0.0), ("5-2000", 2.0)], "7": [("7-4000", 4.0)]},
        )

    def test_one_failed_download_is_skipped_not_fatal(self):
        def fetch(item):
            if item == "b":
                raise OSError("404")

        done, skipped = fetch_people.fetch_each(["a", "b", "c"], fetch)
        self.assertEqual(done, ["a", "c"])
        self.assertEqual([item for item, _ in skipped], ["b"])


class OwnTests(unittest.TestCase):
    def test_own_stage_refuses_while_its_labels_exist(self):
        work = tempfile.mkdtemp()
        images = os.path.join(work, "own", "images")
        os.makedirs(images)
        open(os.path.join(images, "0001.png"), "w").close()
        open(os.path.join(work, "own", "labels-384.csv"), "w").close()
        with self.assertRaises(SystemExit):
            fetch_people.stage_own(work, tempfile.mkdtemp())
        self.assertTrue(os.path.exists(os.path.join(images, "0001.png")))


class FailureTests(unittest.TestCase):
    def test_a_diver_model_failure_stops_the_stage(self):
        with self.assertRaises(SystemExit):
            fetch_people.check_no_people_failure([{"path": "a", "people": []}, {"path": "b", "peopleFailure": "x"}])
        fetch_people.check_no_people_failure([{"path": "a", "people": []}, {"path": "c", "error": "x"}])


if __name__ == "__main__":
    unittest.main()

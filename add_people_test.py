#!/usr/bin/env python3
"""Unit tests for add_people.py and manifest.add_people: the diver detector
added to a published pack's manifest."""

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


manifest = _load("manifest")
add_people = _load("add_people")

PUBLISHED = {
    "formatVersion": 2,
    "packVersion": "2026.11.20.0513",
    "detectors": [{"id": "cfd"}],
    "files": [{"name": "detector.coreml.zip", "engine": "coreml", "size": 1, "sha256": "a"}],
    "credits": [{"name": "RF-DETR", "licence": "Apache-2.0", "text": "Roboflow."}],
}
BLOCK = {"id": "rfdetr-nano-coco-person-384-20261218", "format": "rfdetr", "file": "detector-people"}
CORE = {"name": "detector-people.coreml.zip", "engine": "coreml", "size": 2, "sha256": "b"}
ONNX = {"name": "detector-people.onnx.zip", "engine": "onnx", "size": 3, "sha256": "c"}
CREDIT = add_people.CREDIT


def _write(data):
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return path


class AddPeopleTests(unittest.TestCase):
    def test_adds_only_block_files_and_credit(self):
        out = manifest.add_people(PUBLISHED, BLOCK, [CORE, ONNX], CREDIT)
        self.assertEqual(out["peopleDetector"], BLOCK)
        self.assertEqual(out["files"], PUBLISHED["files"] + [CORE, ONNX])
        self.assertEqual(out["credits"], PUBLISHED["credits"] + [CREDIT])
        self.assertEqual(
            {k: v for k, v in out.items() if k not in ("peopleDetector", "files", "credits")},
            {k: v for k, v in PUBLISHED.items() if k not in ("files", "credits")},
        )

    def test_leaves_the_published_manifest_alone(self):
        manifest.add_people(PUBLISHED, BLOCK, [CORE, ONNX], CREDIT)
        self.assertNotIn("peopleDetector", PUBLISHED)
        self.assertEqual(len(PUBLISHED["files"]), 1)

    def test_refuses_a_manifest_that_already_has_divers(self):
        with self.assertRaises(ValueError):
            manifest.add_people({**PUBLISHED, "peopleDetector": BLOCK}, BLOCK, [CORE, ONNX], CREDIT)

    def test_refuses_files_that_are_not_the_blocks(self):
        with self.assertRaises(ValueError):
            manifest.add_people(PUBLISHED, BLOCK, [CORE, {**ONNX, "name": "other.onnx.zip"}], CREDIT)

    def test_credit_names_the_weights(self):
        self.assertEqual((CREDIT["name"], CREDIT["licence"]), ("RF-DETR Nano (COCO)", "Apache-2.0"))


class MainTests(unittest.TestCase):
    def test_refuses_a_manifest_that_is_not_the_base(self):
        self.assertEqual(add_people.main(["--manifest", _write(b"{}"), "--models", "x", "--block", "y", "--out", "z"]), 1)


if __name__ == "__main__":
    unittest.main()

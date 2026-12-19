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
    "detectors": [{"id": "cfd", "file": "detector"}, {"id": "meg", "file": "detector-megalodon"}],
    "files": [{"name": "detector.coreml.zip", "engine": "coreml", "size": 1, "sha256": "a"}],
    "credits": [{"name": "RF-DETR", "licence": "Apache-2.0", "text": "Roboflow."}],
}
BLOCK = {
    "id": "rfdetr-nano-coco-person-384-20261218",
    "format": "rfdetr",
    "file": "detector-people",
    "inputSize": 384,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "scoreThreshold": 0.35,
    "maxBoxes": 12,
    "classIndex": 1,
    "suppressIoU": 0.5,
}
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


class BlockTests(unittest.TestCase):
    def test_refuses_a_model_name_already_in_the_pack(self):
        clash = {**BLOCK, "file": "detector"}
        core = {**CORE, "name": "detector.coreml.zip"}
        onnx = {**ONNX, "name": "detector.onnx.zip"}
        with self.assertRaises(ValueError):
            manifest.add_people(PUBLISHED, clash, [core, onnx], CREDIT)

    def test_refuses_a_file_the_app_reads_as_another_model(self):
        for file in ("Detector", "DETECTOR-MEGALODON", "Classifier", "bad name", "-x"):
            with self.assertRaises(ValueError, msg=file):
                manifest.add_people(PUBLISHED, {**BLOCK, "file": file}, [
                    {**CORE, "name": f"{file}.coreml.zip"}, {**ONNX, "name": f"{file}.onnx.zip"}], CREDIT)

    def test_refuses_numbers_the_app_cannot_read(self):
        for bad in ({"inputSize": 2049}, {"inputSize": 0}, {"maxBoxes": 0}, {"classIndex": -1},
                    {"mean": [0.5, 0.5]}, {"scoreThreshold": "high"}, {"id": "a+b"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                manifest.add_people(PUBLISHED, {**BLOCK, **bad}, [CORE, ONNX], CREDIT)

    def test_refuses_values_the_app_cannot_read(self):
        for bad in ({"format": "yolo"}, {"suppressIoU": 0}, {"suppressIoU": 1.5}):
            with self.assertRaises(ValueError):
                manifest.add_people(PUBLISHED, {**BLOCK, "suppressIoU": 0.5, **bad}, [CORE, ONNX], CREDIT)


class BuildTests(unittest.TestCase):
    def test_a_bad_block_writes_nothing(self):
        out = tempfile.mkdtemp()
        with self.assertRaises(ValueError):
            add_people.build(PUBLISHED, {**BLOCK, "suppressIoU": 0}, tempfile.mkdtemp(), out)
        self.assertEqual(os.listdir(out), [])


class MainTests(unittest.TestCase):
    def test_refuses_models_converted_for_another_input_size(self):
        import json

        models = os.path.join(tempfile.mkdtemp(), "576")
        os.makedirs(models)
        block = _write(json.dumps({"inputSize": 384}).encode())
        self.assertEqual(add_people.main(["--manifest", _write(b"{}"), "--models", models, "--block", block, "--out", "z"]), 1)

    def test_refuses_a_manifest_that_is_not_the_base(self):
        import json

        models = os.path.join(tempfile.mkdtemp(), "384")
        os.makedirs(models)
        block = _write(json.dumps({"inputSize": 384}).encode())
        self.assertEqual(add_people.main(["--manifest", _write(b"{}"), "--models", models, "--block", block, "--out", "z"]), 1)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Unit tests for bench_photos.py: the benchmark's photo fingerprints,
media types and which photos it compares on."""

import importlib.util
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_spec = importlib.util.spec_from_file_location("bench_photos", os.path.join(_HERE, "bench_photos.py"))
bench_photos = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_photos)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20 + b"\x00\x00\x00\x00IEND\xaeB`\x82"
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 20 + b"\xff\xd9"


def row(i, group="fish", underwater="yes", sample="natural", source="inaturalist"):
    return {"source": source, "id": str(i), "group": group, "underwater": underwater, "sample": sample}


class MediaTypeTests(unittest.TestCase):
    def test_a_png_saved_as_jpg_is_read_as_png(self):
        self.assertEqual(bench_photos.media_type(PNG), "image/png")

    def test_jpeg_gif_and_webp_are_known(self):
        self.assertEqual(bench_photos.media_type(JPEG), "image/jpeg")
        self.assertEqual(bench_photos.media_type(b"GIF89a" + b"\x00" * 10), "image/gif")
        self.assertEqual(bench_photos.media_type(b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 10), "image/webp")

    def test_anything_else_is_refused(self):
        with self.assertRaises(ValueError):
            bench_photos.media_type(b"<html>not a photo</html>")


class HashTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.photos = self.dir.name
        self.rows = [row(1), row(2), row(3)]
        for r, data in zip(self.rows, (JPEG, PNG, b"\xff\xd8\xff\xe1" + b"\x00" * 20 + b"\xff\xd9")):
            with open(os.path.join(self.photos, bench_photos.photo_key(r) + ".jpg"), "wb") as f:
                f.write(data)
        self.path = os.path.join(self.photos, "hashes.csv")

    def tearDown(self):
        self.dir.cleanup()

    def test_the_photo_key_is_the_photo_files_name(self):
        self.assertEqual(bench_photos.photo_key(row(7)), "inaturalist_7")

    def test_hashes_round_trip(self):
        self.assertEqual(bench_photos.write_hashes(self.rows, self.photos, self.path), 3)
        hashes = bench_photos.read_hashes(self.path)
        self.assertEqual(sorted(hashes), ["inaturalist_1", "inaturalist_2", "inaturalist_3"])
        self.assertEqual(hashes["inaturalist_2"][1], len(PNG))

    def test_a_missing_changed_or_unrecorded_photo_is_a_problem(self):
        bench_photos.write_hashes(self.rows[:2], self.photos, self.path)
        hashes = bench_photos.read_hashes(self.path)
        with open(os.path.join(self.photos, "inaturalist_1.jpg"), "ab") as f:
            f.write(b"edited")
        os.remove(os.path.join(self.photos, "inaturalist_2.jpg"))
        extra = row(4)
        usable, problems = bench_photos.check_photos(self.rows + [extra], self.photos, hashes)
        self.assertEqual(
            problems,
            {"inaturalist_1": "changed", "inaturalist_2": "missing", "inaturalist_3": "unrecorded", "inaturalist_4": "missing"},
        )
        self.assertEqual(usable, [])

    def test_a_photo_that_is_not_an_image_is_unsupported(self):
        with open(os.path.join(self.photos, "inaturalist_1.jpg"), "wb") as f:
            f.write(b"<html>gone</html>")
        bench_photos.write_hashes(self.rows, self.photos, self.path)
        usable, problems = bench_photos.check_photos(self.rows, self.photos, bench_photos.read_hashes(self.path))
        self.assertEqual(problems, {"inaturalist_1": "unsupported"})
        self.assertEqual(len(usable), 2)

    def test_a_truncated_photo_is_corrupt(self):
        with open(os.path.join(self.photos, "inaturalist_1.jpg"), "wb") as f:
            f.write(b"\xff\xd8\xff")
        bench_photos.write_hashes(self.rows, self.photos, self.path)
        usable, problems = bench_photos.check_photos(self.rows, self.photos, bench_photos.read_hashes(self.path))
        self.assertEqual(problems, {"inaturalist_1": "corrupt"})
        self.assertEqual(len(usable), 2)

    def test_a_photo_that_cannot_be_read_is_unreadable(self):
        bench_photos.write_hashes(self.rows, self.photos, self.path)
        hashes = bench_photos.read_hashes(self.path)
        real = bench_photos._read

        def failing(path):
            if path.endswith("inaturalist_2.jpg"):
                raise PermissionError("denied")
            return real(path)

        bench_photos._read = failing
        try:
            usable, problems = bench_photos.check_photos(self.rows, self.photos, hashes)
        finally:
            bench_photos._read = real
        self.assertEqual(problems, {"inaturalist_2": "unreadable"})
        self.assertEqual(len(usable), 2)

    def test_a_photo_too_large_for_a_model_is_left_out(self):
        big = b"GIF89a" + b"\x00" * (bench_photos.MAX_IMAGE_BYTES + 1) + b";"
        with open(os.path.join(self.photos, "inaturalist_2.jpg"), "wb") as f:
            f.write(big)
        bench_photos.write_hashes(self.rows, self.photos, self.path)
        usable, problems = bench_photos.check_photos(self.rows, self.photos, bench_photos.read_hashes(self.path))
        self.assertEqual(problems, {"inaturalist_2": "too large"})
        self.assertEqual(len(usable), 2)

    def test_an_unchanged_photo_is_usable(self):
        bench_photos.write_hashes(self.rows, self.photos, self.path)
        usable, problems = bench_photos.check_photos(self.rows, self.photos, bench_photos.read_hashes(self.path))
        self.assertEqual((len(usable), problems), (3, {}))


class SelectionTests(unittest.TestCase):
    def test_compared_rows_are_held_out_underwater_natural_inaturalist(self):
        rows = [
            row(1),
            row(2),
            row(3, underwater="no"),
            row(4, sample="top-up"),
            row(5, source="commons"),
            row(6),
        ]
        per_photo = {"1": {"held_out": True}, "2": {"held_out": False}, "3": {"held_out": True}, "4": {"held_out": True}}
        self.assertEqual([r["id"] for r in bench_photos.compared_rows(rows, per_photo)], ["1"])

    def test_the_trial_subset_is_stable_and_spread_over_groups(self):
        rows = [row(10 * n + i, group=g) for n, g in enumerate(("fish", "crabs", "coral")) for i in range(5)]
        first = bench_photos.trial_subset(rows, 6)
        self.assertEqual(first, bench_photos.trial_subset(list(reversed(rows)), 6))
        self.assertEqual(sorted(r["group"] for r in first), ["coral", "coral", "crabs", "crabs", "fish", "fish"])

    def test_a_trial_larger_than_the_set_takes_every_row(self):
        rows = [row(i) for i in range(3)]
        self.assertEqual(len(bench_photos.trial_subset(rows, 10)), 3)


if __name__ == "__main__":
    unittest.main()

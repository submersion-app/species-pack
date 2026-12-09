#!/usr/bin/env python3
"""Unit tests for bench_answers.py: the stored answers a rerun reuses, and
the batches still being answered."""

import importlib.util
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_spec = importlib.util.spec_from_file_location("bench_answers", os.path.join(_HERE, "bench_answers.py"))
bench_answers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_answers)
import bench_providers  # noqa: E402

OPUS = bench_providers.parse_config("claude:claude-opus-5-5")
OK = bench_providers.Answer("ok", "Chromis viridis", 0.7, 1500, 300)


class AnswerStoreTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = bench_answers.answers_path(OPUS, root=self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def test_the_folder_name_is_safe_on_every_platform(self):
        folder = os.path.basename(os.path.dirname(self.path))
        self.assertNotIn(":", folder)
        self.assertNotIn("=", folder)
        self.assertTrue(self.path.endswith(f"prompt-{bench_providers.PROMPT_VERSION}.jsonl"))

    def test_no_model_name_can_place_a_file_outside_the_root(self):
        odd = bench_providers.ModelConfig("claude", "../" * 12 + "tmp/x", (("effort", "../" * 12 + "y"),))
        for path in (bench_answers.answers_path(odd, root=self.dir.name), bench_answers.pending_path(odd, root=self.dir.name)):
            real = os.path.realpath(path)
            self.assertEqual(os.path.commonpath([real, os.path.realpath(self.dir.name)]), os.path.realpath(self.dir.name))
            self.assertNotIn("..", os.path.relpath(real, os.path.realpath(self.dir.name)).split(os.sep))

    def test_nothing_stored_reads_as_empty(self):
        self.assertEqual(bench_answers.load_answers(self.path), {})

    def test_answers_round_trip_and_a_later_line_wins(self):
        bench_answers.append_answer(self.path, "inaturalist_1", "abc", OK, batch=True)
        later = bench_providers.Answer("refusal", None, None, 1500, 10, "bio")
        bench_answers.append_answer(self.path, "inaturalist_1", "abc", later, batch=False)
        stored = bench_answers.load_answers(self.path)
        self.assertEqual(list(stored), [("inaturalist_1", "abc")])
        record = stored[("inaturalist_1", "abc")]
        self.assertEqual((record["status"], record["note"], record["batch"]), ("refusal", "bio", False))
        self.assertIn("at", record)

    def test_a_changed_photo_is_a_different_answer(self):
        bench_answers.append_answer(self.path, "inaturalist_1", "abc", OK, batch=True)
        self.assertNotIn(("inaturalist_1", "def"), bench_answers.load_answers(self.path))


class AskAgainTests(unittest.TestCase):
    def test_only_an_answer_cut_off_under_a_lower_limit_is_asked_again(self):
        ask = bench_answers.needs_asking_again
        self.assertTrue(ask({"status": "truncated", "tokens_out": 16000}, 64000))
        self.assertFalse(ask({"status": "truncated", "tokens_out": 64000}, 64000))
        self.assertFalse(ask({"status": "ok", "tokens_out": 16000}, 64000))
        self.assertFalse(ask({"status": "refusal", "tokens_out": 900}, 64000))

    def test_the_current_limit_is_the_default(self):
        cut = {"status": "truncated", "tokens_out": bench_providers.MAX_TOKENS - 1}
        self.assertTrue(bench_answers.needs_asking_again(cut))


class PendingTests(unittest.TestCase):
    def test_pending_batches_round_trip_and_clear(self):
        with tempfile.TemporaryDirectory() as root:
            path = bench_answers.pending_path(OPUS, root=root)
            self.assertEqual(bench_answers.load_pending(path), {"batches": [], "items": {}})
            pending = {"batches": ["batch_1"], "items": {"inaturalist_1": ["inaturalist_1", "abc"]}}
            bench_answers.save_pending(path, pending)
            self.assertEqual(bench_answers.load_pending(path), pending)
            bench_answers.clear_pending(path)
            self.assertEqual(bench_answers.load_pending(path), {"batches": [], "items": {}})


if __name__ == "__main__":
    unittest.main()

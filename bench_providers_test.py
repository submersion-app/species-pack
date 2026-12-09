#!/usr/bin/env python3
"""Unit tests for bench_providers.py: model configurations, the prompt,
and the Claude provider's requests and answers, against fake clients."""

import importlib.util
import json
import os
import sys
import unittest
from types import SimpleNamespace as NS

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_spec = importlib.util.spec_from_file_location("bench_providers", os.path.join(_HERE, "bench_providers.py"))
bench_providers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_providers)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20
ROW = {"region": "red-sea", "lat": "29.4", "lon": "34.6", "label_name": "Ctenochaetus striatus", "gbif_key": "1"}
OPUS = bench_providers.parse_config("claude:claude-opus-5-5")


def usage(i=100, o=20, cache_read=0, cache_write=0):
    return NS(input_tokens=i, output_tokens=o, cache_read_input_tokens=cache_read, cache_creation_input_tokens=cache_write)


def message(stop="end_turn", text='{"scientific_name": "Ctenochaetus striatus", "confidence": 0.9}', u=None, details=None):
    content = [NS(type="thinking", thinking=""), NS(type="text", text=text)] if text is not None else []
    return NS(stop_reason=stop, stop_details=details, content=content, usage=u or usage())


class ConfigTests(unittest.TestCase):
    def test_a_claude_config_defaults_to_medium_effort(self):
        self.assertEqual(OPUS.slug, "claude:claude-opus-5-5:effort=medium")

    def test_a_slug_parses_back_to_the_same_config(self):
        high = bench_providers.parse_config("claude:claude-haiku-5-5:effort=high")
        self.assertEqual(bench_providers.parse_config(high.slug), high)
        self.assertEqual(dict(high.settings), {"effort": "high"})

    def test_a_model_or_setting_that_could_be_a_path_is_refused(self):
        for text in ("claude:foo/../../tmp", "claude:..", "claude:a\\b", "claude:claude-opus-5-5:effort=../x"):
            with self.assertRaises(ValueError, msg=text):
                bench_providers.parse_config(text)

    def test_an_unknown_provider_is_refused(self):
        with self.assertRaises(ValueError):
            bench_providers.provider_for(bench_providers.parse_config("nobody:model-x"))

    def test_spaces_around_a_config_are_ignored(self):
        self.assertEqual(bench_providers.parse_config(" claude:claude-opus-5-5 "), OPUS)

    def test_a_config_without_a_model_is_refused(self):
        for text in ("", "claude", "claude:"):
            with self.assertRaises(ValueError):
                bench_providers.parse_config(text)

    def test_a_setting_the_provider_never_sends_is_refused(self):
        # It would change the slug but not the request.
        for text in ("claude:claude-opus-5-5:efort=high", "claude:claude-opus-5-5:high"):
            with self.assertRaises(ValueError):
                bench_providers.parse_config(text)


class PromptTests(unittest.TestCase):
    def test_the_prompt_rounds_the_place_and_never_names_the_label(self):
        text = bench_providers.prompt_text(ROW)
        self.assertIn("Region: red sea, near latitude 29, longitude 35.", text)
        self.assertNotIn("Ctenochaetus", text)


class FingerprintTests(unittest.TestCase):
    def test_the_answer_fingerprint_follows_the_photo_and_its_prompt(self):
        fp = bench_providers.answer_fingerprint
        same = dict(ROW, lat="29.2")
        moved = dict(ROW, region="hawaii")
        self.assertEqual(fp("abc", ROW), fp("abc", same))
        self.assertNotEqual(fp("abc", ROW), fp("abc", moved))
        self.assertNotEqual(fp("abc", ROW), fp("abd", ROW))


class ClaudeRequestTests(unittest.TestCase):
    def test_the_request_carries_the_real_media_type_effort_and_schema(self):
        p = bench_providers.ClaudeProvider(client=object()).request_params(OPUS, ROW, PNG)
        image = p["messages"][0]["content"][0]
        self.assertEqual(image["source"]["media_type"], "image/png")
        self.assertEqual(p["max_tokens"], 64000)
        self.assertEqual(p["model"], "claude-opus-5-5")
        self.assertEqual(
            p["output_config"], {"effort": "medium", "format": {"type": "json_schema", "schema": bench_providers.ANSWER_SCHEMA}}
        )
        self.assertNotIn("fallbacks", p)


class ClaudeAnswerTests(unittest.TestCase):
    def setUp(self):
        self.provider = bench_providers.ClaudeProvider(client=object())

    def test_an_answer_is_read_from_the_text_block(self):
        a = self.provider.answer_from_message(message())
        self.assertEqual((a.status, a.name, a.confidence, a.tokens_in, a.tokens_out), ("ok", "Ctenochaetus striatus", 0.9, 100, 20))

    def test_cache_reads_and_writes_count_as_input(self):
        a = self.provider.answer_from_message(message(u=usage(100, 20, cache_read=30, cache_write=5)))
        self.assertEqual(a.tokens_in, 135)

    def test_a_refusal_is_recorded_with_its_category(self):
        a = self.provider.answer_from_message(message(stop="refusal", text=None, details=NS(category="bio")))
        self.assertEqual((a.status, a.name, a.confidence, a.note), ("refusal", None, None, "bio"))

    def test_a_confidence_outside_zero_to_one_is_invalid(self):
        a = self.provider.answer_from_message(message(text='{"scientific_name": "Chromis viridis", "confidence": 85}'))
        self.assertEqual((a.status, a.name, a.confidence), ("invalid", "Chromis viridis", 85.0))

    def test_a_cut_off_answer_is_truncated(self):
        a = self.provider.answer_from_message(message(stop="max_tokens", text='{"scientific'))
        self.assertEqual((a.status, a.name), ("truncated", None))

    def test_asking_streams_the_request_and_reads_the_answer(self):
        sent = []

        class Stream:
            def __enter__(self):
                return NS(get_final_message=message)

            def __exit__(self, *exc):
                return False

        client = NS(messages=NS(stream=lambda **kw: sent.append(kw) or Stream()))
        a = bench_providers.ClaudeProvider(client=client).ask(OPUS, ROW, PNG)
        self.assertEqual((a.status, len(sent), sent[0]["model"]), ("ok", 1, "claude-opus-5-5"))
        self.assertEqual(sent[0]["max_tokens"], bench_providers.MAX_TOKENS)


class BatchTests(unittest.TestCase):
    def test_chunks_stay_under_the_limit(self):
        size = lambda x: x  # noqa: E731
        self.assertEqual(bench_providers.chunk_by_size([60, 60, 60], size, 100), [[60], [60], [60]])
        self.assertEqual(bench_providers.chunk_by_size([40, 40, 40], size, 100), [[40, 40], [40]])
        self.assertEqual(bench_providers.chunk_by_size([], size, 100), [])

    def test_submitting_splits_large_batches_and_returns_every_id(self):
        created = []

        def create(requests):
            created.append(requests)
            return NS(id=f"batch_{len(created)}")

        client = NS(messages=NS(batches=NS(create=create)))
        provider = bench_providers.ClaudeProvider(client=client)
        items = [(f"photo_{i}", ROW, PNG) for i in range(3)]
        one = len(json.dumps({"custom_id": "photo_0", "params": provider.request_params(OPUS, ROW, PNG)}))
        ids = provider.submit_batches(OPUS, items, limit=one * 2 + 1)
        self.assertEqual(ids, ["batch_1", "batch_2"])
        self.assertEqual([r["custom_id"] for r in created[0]], ["photo_0", "photo_1"])

    def test_each_batch_id_is_reported_as_soon_as_it_is_created(self):
        created, reported = [], []

        def create(requests):
            created.append(requests)
            if len(created) == 2:
                raise ConnectionError("network down")
            return NS(id=f"batch_{len(created)}")

        provider = bench_providers.ClaudeProvider(client=NS(messages=NS(batches=NS(create=create))))
        items = [(f"photo_{i}", ROW, PNG) for i in range(3)]
        one = len(json.dumps({"custom_id": "photo_0", "params": provider.request_params(OPUS, ROW, PNG)}))
        with self.assertRaises(ConnectionError):
            provider.submit_batches(OPUS, items, limit=one * 2 + 1, on_submitted=reported.append)
        self.assertEqual(reported, ["batch_1"])

    def test_batches_are_built_and_sent_one_at_a_time(self):
        read, seen_at_create = [], []

        def items():
            for i in range(6):
                read.append(i)
                yield (f"photo_{i}", ROW, PNG)

        def create(requests):
            seen_at_create.append(len(read))
            return NS(id=f"batch_{len(seen_at_create)}")

        provider = bench_providers.ClaudeProvider(client=NS(messages=NS(batches=NS(create=create))))
        one = len(json.dumps({"custom_id": "photo_0", "params": provider.request_params(OPUS, ROW, PNG)}))
        ids = provider.submit_batches(OPUS, items(), limit=one * 2 + 1)
        self.assertEqual(ids, ["batch_1", "batch_2", "batch_3"])
        # Each batch is sent before the photos of the next one are read.
        self.assertEqual(seen_at_create[0], 3)
        self.assertLess(seen_at_create[0], 6)

    def test_batch_results_map_errors_to_exceptions(self):
        results = [
            NS(custom_id="a", result=NS(type="succeeded", message=message())),
            NS(custom_id="b", result=NS(type="errored", error=NS(type="api_error"))),
            NS(custom_id="c", result=NS(type="expired")),
        ]
        client = NS(messages=NS(batches=NS(results=lambda batch_id: iter(results), retrieve=lambda batch_id: NS(processing_status="ended"))))
        provider = bench_providers.ClaudeProvider(client=client)
        out = provider.batch_answers("batch_1")
        self.assertEqual(out["a"].status, "ok")
        self.assertIsInstance(out["b"], Exception)
        self.assertIsInstance(out["c"], Exception)
        self.assertEqual(provider.batch_state("batch_1"), "ended")

    def test_an_errored_result_names_the_kind_of_error_inside_its_envelope(self):
        envelope = NS(type="error", error=NS(type="invalid_request_error", message="bad image"))
        results = [NS(custom_id="a", result=NS(type="errored", error=envelope))]
        provider = bench_providers.ClaudeProvider(client=NS(messages=NS(batches=NS(results=lambda batch_id: iter(results)))))
        self.assertEqual(str(provider.batch_answers("batch_1")["a"]), "errored: invalid_request_error")

    def test_an_answer_that_cannot_be_read_is_kept_as_an_error_not_raised(self):
        odd = message(text='["not", "an", "object"]')
        results = [NS(custom_id="a", result=NS(type="succeeded", message=odd)), NS(custom_id="b", result=NS(type="succeeded", message=message()))]
        provider = bench_providers.ClaudeProvider(client=NS(messages=NS(batches=NS(results=lambda batch_id: iter(results)))))
        out = provider.batch_answers("batch_1")
        self.assertIsInstance(out["a"], Exception)
        self.assertEqual(out["b"].status, "ok")


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Unit tests for benchmark.py, end to end on a tiny test set in a
temporary folder, with a fake provider and a fake GBIF."""

import csv
import importlib.util
import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_spec = importlib.util.spec_from_file_location("benchmark", os.path.join(_HERE, "benchmark.py"))
benchmark = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark)
import bench_answers  # noqa: E402
import bench_photos  # noqa: E402
import bench_providers  # noqa: E402
import manifest as pack_manifest  # noqa: E402

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 20 + b"\xff\xd9"
PACK_FILES = [{"name": "classifier", "sha256": "abc"}]
COLUMNS = ["source", "id", "group", "underwater", "sample", "region", "lat", "lon", "created", "page_url", "label_name", "gbif_key"]
CONFIG = "fake:fake-model"


class FakeProvider:
    calls = []
    submitted = []
    fail_ids = set()
    answers = {}

    def __init__(self, client=None):
        pass

    def ask(self, config, row, image):
        FakeProvider.calls.append(row["id"])
        if row["id"] in FakeProvider.fail_ids and (FakeProvider.fail_model in (None, config.model)):
            raise RuntimeError("overloaded")
        return bench_providers.Answer("ok", "Right one" if int(row["id"]) % 2 else "Wrong one", 0.9, 1000, 500)

    fail_second_batch = False
    fail_model = None

    def submit_batches(self, config, items, limit=None, on_submitted=None):
        items = list(items)
        chunks = [items[: len(items) // 2], items[len(items) // 2 :]] if FakeProvider.fail_second_batch else [items]
        ids = []
        for n, chunk in enumerate(chunks):
            if n == 1:
                FakeProvider.fail_second_batch = False
                raise ConnectionError("network down")
            FakeProvider.submitted.append([cid for cid, _, _ in chunk])
            for cid, row, image in chunk:
                FakeProvider.answers[cid] = self.ask(config, row, image)
            ids.append(f"batch_{len(FakeProvider.submitted)}")
            if on_submitted:
                on_submitted(ids[-1])
        return ids

    def batch_state(self, batch_id):
        return "ended"

    def batch_answers(self, batch_id):
        return dict(FakeProvider.answers)


def fake_fetch(url):
    if "/species/match" in url:
        if "Right" in url:
            return {"matchType": "EXACT", "rank": "SPECIES", "status": "ACCEPTED", "usageKey": 1, "speciesKey": 1, "genusKey": 9}
        return {"matchType": "EXACT", "rank": "SPECIES", "status": "ACCEPTED", "usageKey": 2, "speciesKey": 2, "genusKey": 9}
    return {"key": 1, "speciesKey": 1, "genusKey": 9, "rank": "SPECIES"}


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        FakeProvider.calls, FakeProvider.submitted, FakeProvider.fail_ids, FakeProvider.answers = [], [], set(), {}
        FakeProvider.fail_second_batch = False
        FakeProvider.fail_model = None
        bench_providers.PROVIDERS["fake"] = FakeProvider
        self.dir = tempfile.TemporaryDirectory()
        d = self.dir.name
        self.pack = os.path.join(d, "pack")
        self.work = os.path.join(d, "work")
        os.makedirs(self.pack)
        os.makedirs(os.path.join(self.work, "photos"))
        # A manifest as build_pack.py writes one, so the pack is read as a
        # real pack is.
        manifest = pack_manifest.build_manifest(
            pack_version="P1",
            detector_set="both",
            classifier_id="bioclip-2-vitl14-2957b32",
            embedding_size=768,
            files=PACK_FILES,
            credits=[],
            naming={"provisional": True},
        )
        self.write(os.path.join(self.pack, "manifest.json"), manifest)
        self.write(os.path.join(self.work, "results.json"), {"pack": "P1", "files": {"classifier": "abc"}})
        self.rows = [
            {
                "source": "inaturalist",
                "id": str(i),
                "group": "fish" if i < 4 else "crabs",
                "underwater": "yes",
                "sample": "natural",
                "region": "red-sea",
                "lat": "29",
                "lon": "35",
                "created": "2025-01-01",
                "page_url": f"https://www.inaturalist.org/observations/{i}",
                "label_name": "Right one",
                "gbif_key": "1",
            }
            for i in range(1, 7)
        ]
        entry = {
            "named": False,
            "confident": False,
            "top1_right": False,
            "top_gbif_key": None,
            "in_pack": True,
            "side": 120,
            "named_right": False,
            "confident_right": False,
            "confident_wrong": False,
            "group": "fish",
            "sample": "natural",
            "gbif_key": "1",
        }
        self.per_photo = {"both centreCrop": {r["id"]: dict(entry, held_out=True) for r in self.rows}}
        self.write(os.path.join(self.work, "per_photo.json"), self.per_photo)
        self.csv = os.path.join(d, "set.csv")
        with open(self.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(self.rows)
        for r in self.rows:
            with open(bench_photos.photo_path(os.path.join(self.work, "photos"), r), "wb") as f:
                f.write(JPEG[:-2] + r["id"].encode() + JPEG[-2:])
        self.hashes = os.path.join(d, "hashes.csv")
        bench_photos.write_hashes(self.rows, os.path.join(self.work, "photos"), self.hashes)
        self.prices = os.path.join(d, "prices.json")
        self.write(self.prices, {"checked": "2026-12-08", "models": {
                "fake-model": {"input": 1.0, "output": 5.0, "batch_discount": 0.5, "training_cutoff": None},
                "fake-model-2": {"input": 1.0, "output": 5.0, "batch_discount": 0.5, "training_cutoff": None},
            }})
        self.root = os.path.join(d, "bench")
        self.history = os.path.join(d, "history.jsonl")
        self.page = os.path.join(d, "README.md")
        self.out = []

    def tearDown(self):
        del bench_providers.PROVIDERS["fake"]
        self.dir.cleanup()

    def read_text(self, path):
        with open(path, encoding="utf-8") as f:
            return f.read()

    def write(self, path, data):
        with open(path, "w") as f:
            json.dump(data, f)

    def run_bench(self, **kw):
        options = dict(
            pack=self.pack,
            configs=[CONFIG],
            work=self.work,
            yes=True,
            csv_path=self.csv,
            hashes_path=self.hashes,
            prices_path=self.prices,
            root=self.root,
            gbif_cache=os.path.join(self.dir.name, "gbif.json"),
            history=self.history,
            page=self.page,
            fetch=fake_fetch,
            sleep=lambda s: None,
            out=self.out.append,
            today="2026-12-08",
        )
        options.update(kw)
        return benchmark.run(**options)

    def test_a_mismatched_pack_version_is_refused(self):
        self.write(os.path.join(self.work, "results.json"), {"pack": "P0"})
        with self.assertRaises(SystemExit) as e:
            self.run_bench()
        self.assertIn("P0", str(e.exception))

    def test_scores_of_other_files_under_the_same_version_are_refused(self):
        self.write(os.path.join(self.work, "results.json"), {"pack": "P1", "files": {"classifier": "other"}})
        with self.assertRaises(SystemExit) as e:
            self.run_bench()
        self.assertIn("files", str(e.exception))

    def test_a_missing_setup_is_refused(self):
        self.write(os.path.join(self.work, "per_photo.json"), {"cfd padSquare": {}})
        with self.assertRaises(SystemExit) as e:
            self.run_bench()
        self.assertIn("both centreCrop", str(e.exception))

    def test_per_photo_from_an_older_scorer_is_refused(self):
        old = {"both centreCrop": {r["id"]: {"held_out": True, "named_right": False} for r in self.rows}}
        self.write(os.path.join(self.work, "per_photo.json"), old)
        with self.assertRaises(SystemExit) as e:
            self.run_bench()
        self.assertIn("score.py", str(e.exception))

    def test_a_full_run_by_batches_writes_the_report_and_history(self):
        self.assertEqual(self.run_bench(), 0)
        self.assertEqual(len(FakeProvider.submitted), 1)
        self.assertTrue(os.path.exists(os.path.join(self.root, "report.md")))
        with open(self.history) as f:
            records = [json.loads(line) for line in f]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["figures"]["all"]["top1_cloud"]["hits"], 3)
        self.assertTrue(records[0]["batch"])
        self.assertIn("fake:fake-model", self.read_text(self.page))

    def test_a_trial_run_asks_directly_and_leaves_the_history_alone(self):
        self.run_bench(limit=4)
        self.assertEqual(len(FakeProvider.calls), 4)
        self.assertEqual(FakeProvider.submitted, [])
        self.assertFalse(os.path.exists(self.history))
        self.assertIn("Trial run of 4 photos", self.read_text(os.path.join(self.root, "report.md")))

    def test_a_rerun_asks_nothing_new(self):
        self.run_bench(direct=True)
        calls = len(FakeProvider.calls)
        self.run_bench(direct=True)
        self.assertEqual(len(FakeProvider.calls), calls)

    def test_a_pending_batch_is_collected_not_submitted_again(self):
        config = bench_providers.parse_config(CONFIG)
        FakeProvider.answers = {
            bench_photos.photo_key(r): bench_providers.Answer("ok", "Right one", 0.9, 1000, 500) for r in self.rows
        }
        hashes = bench_photos.read_hashes(self.hashes)
        pending = {
            "batches": ["batch_old"],
            "items": {
                bench_photos.photo_key(r): [bench_photos.photo_key(r), bench_providers.answer_fingerprint(hashes[bench_photos.photo_key(r)][0], r)]
                for r in self.rows
            },
        }
        bench_answers.save_pending(bench_answers.pending_path(config, root=self.root), pending)
        self.run_bench()
        self.assertEqual(FakeProvider.submitted, [])
        self.assertEqual(len(bench_answers.load_answers(bench_answers.answers_path(config, root=self.root))), 6)
        self.assertEqual(bench_answers.load_pending(bench_answers.pending_path(config, root=self.root)), {"batches": [], "items": {}})

    def test_a_batch_already_submitted_is_kept_when_a_later_one_fails(self):
        FakeProvider.fail_second_batch = True
        with self.assertRaises(ConnectionError):
            self.run_bench()
        config = bench_providers.parse_config(CONFIG)
        pending = bench_answers.load_pending(bench_answers.pending_path(config, root=self.root))
        self.assertEqual(pending["batches"], ["batch_1"])
        first = FakeProvider.submitted[0]
        FakeProvider.calls = []
        self.run_bench()
        resubmitted = [cid for batch in FakeProvider.submitted[1:] for cid in batch]
        self.assertEqual(sorted(resubmitted + first), sorted(bench_photos.photo_key(r) for r in self.rows))
        self.assertFalse(set(first) & set(resubmitted))

    def test_a_full_run_with_unanswered_photos_stays_out_of_the_history(self):
        FakeProvider.fail_ids = {"2"}
        self.assertEqual(self.run_bench(direct=True, limit=None), 1)
        self.assertFalse(os.path.exists(self.history))
        self.assertTrue(any("not added to the history" in line for line in self.out))
        FakeProvider.fail_ids = set()
        FakeProvider.calls = []
        self.assertEqual(self.run_bench(direct=True), 0)
        self.assertEqual(FakeProvider.calls, ["2"])
        with open(self.history) as f:
            self.assertEqual(len(f.readlines()), 1)

    def test_photos_asked_again_in_the_same_run_are_not_reported_unanswered(self):
        FakeProvider.fail_second_batch = True
        with self.assertRaises(ConnectionError):
            self.run_bench()
        self.out.clear()
        self.assertEqual(self.run_bench(), 0)
        self.assertFalse(any("left unanswered" in line for line in self.out))

    def test_a_run_that_compared_no_photo_stays_out_of_the_history(self):
        with open(self.hashes, "w", encoding="utf-8") as f:
            f.write("key,sha256,bytes\n")
        self.assertEqual(self.run_bench(), 1)
        self.assertFalse(os.path.exists(self.history))
        self.assertTrue(any("no photo was compared" in line for line in self.out))

    def test_a_zero_limit_is_refused_not_read_as_a_full_run(self):
        with self.assertRaises(SystemExit):
            self.run_bench(limit=0)
        self.assertEqual((FakeProvider.calls, FakeProvider.submitted), ([], []))

    def test_a_model_named_twice_is_asked_once(self):
        self.assertEqual(self.run_bench(configs=[CONFIG, " " + CONFIG], direct=True), 0)
        self.assertEqual(len(FakeProvider.calls), 6)
        with open(self.history) as f:
            self.assertEqual(len(f.readlines()), 1)

    def test_a_label_changed_since_scoring_is_refused_before_any_call(self):
        self.per_photo["both centreCrop"]["3"]["gbif_key"] = "99"
        self.write(os.path.join(self.work, "per_photo.json"), self.per_photo)
        with self.assertRaises(SystemExit) as e:
            self.run_bench(direct=True)
        self.assertIn("score.py", str(e.exception))
        self.assertEqual(FakeProvider.calls, [])

    def test_a_photo_whose_prompt_changed_is_asked_again(self):
        self.run_bench(direct=True)
        self.rows[2]["region"] = "hawaii"
        with open(self.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(self.rows)
        FakeProvider.calls = []
        self.run_bench(direct=True)
        self.assertEqual(FakeProvider.calls, ["3"])

    def test_an_answer_cut_off_under_a_lower_limit_is_asked_again(self):
        self.run_bench(direct=True)
        path = bench_answers.answers_path(bench_providers.parse_config(CONFIG), root=self.root)
        with open(path) as f:
            stored = {r["key"]: r for r in map(json.loads, f)}
        with open(path, "a") as f:
            for key, tokens in (("inaturalist_3", bench_providers.MAX_TOKENS - 1), ("inaturalist_4", bench_providers.MAX_TOKENS)):
                cut = dict(stored[key], status="truncated", name=None, confidence=None, tokens_out=tokens)
                f.write(json.dumps(cut) + "\n")
        FakeProvider.calls = []
        self.run_bench(direct=True)
        # Cut off at the current limit, it would be cut off again: left alone.
        self.assertEqual(FakeProvider.calls, ["3"])

    def test_a_trial_with_unanswered_photos_exits_with_an_error(self):
        FakeProvider.fail_ids = {"2"}
        self.assertEqual(self.run_bench(limit=6), 1)
        self.assertFalse(os.path.exists(self.history))

    def test_a_held_out_photo_the_scorer_never_scored_is_refused(self):
        del self.per_photo["both centreCrop"]["4"]
        self.write(os.path.join(self.work, "per_photo.json"), self.per_photo)
        with self.assertRaises(SystemExit) as e:
            self.run_bench(direct=True)
        self.assertIn("score.py", str(e.exception))
        self.assertEqual(FakeProvider.calls, [])

    def test_no_model_enters_the_history_while_another_is_incomplete(self):
        two = [CONFIG, "fake:fake-model-2"]
        FakeProvider.fail_ids, FakeProvider.fail_model = {"2"}, "fake-model-2"
        self.assertEqual(self.run_bench(configs=two, direct=True), 1)
        self.assertFalse(os.path.exists(self.history))
        FakeProvider.fail_ids = set()
        self.assertEqual(self.run_bench(configs=two, direct=True), 0)
        with open(self.history) as f:
            self.assertEqual(sorted(json.loads(line)["config"] for line in f), [CONFIG, "fake:fake-model-2"])

    def test_the_report_shows_genus_and_paid_second_opinion_costs(self):
        self.run_bench()
        text = self.read_text(os.path.join(self.root, "report.md"))
        self.assertIn("Top-1 genus, on-device / cloud", text)
        self.assertIn("$ per extra right, paid", text)

    def test_a_changed_photo_is_never_sent(self):
        with open(bench_photos.photo_path(os.path.join(self.work, "photos"), self.rows[0]), "ab") as f:
            f.write(b"edited")
        self.run_bench(direct=True)
        self.assertNotIn("1", FakeProvider.calls)
        self.assertIn("1 photos left out", self.read_text(os.path.join(self.root, "report.md")))

    def test_a_cost_over_the_ceiling_stops_before_any_call(self):
        with self.assertRaises(SystemExit):
            self.run_bench(max_usd=0.000001)
        self.assertEqual((FakeProvider.calls, FakeProvider.submitted), ([], []))

    def test_declining_the_estimate_stops_before_any_call(self):
        with self.assertRaises(SystemExit):
            self.run_bench(yes=False, ask=lambda prompt: "n")
        self.assertEqual(FakeProvider.calls, [])

    def test_an_api_error_is_reported_and_not_stored(self):
        FakeProvider.fail_ids = {"2"}
        self.run_bench(direct=True)
        config = bench_providers.parse_config(CONFIG)
        stored = bench_answers.load_answers(bench_answers.answers_path(config, root=self.root))
        self.assertEqual(len(stored), 5)
        self.assertTrue(any("inaturalist_2" in line for line in self.out))

    def test_the_report_command_asks_nothing(self):
        self.run_bench(direct=True)
        calls = len(FakeProvider.calls)
        self.assertEqual(self.run_bench(offline=True), 0)
        self.assertEqual(len(FakeProvider.calls), calls)

    def test_the_spending_option_says_it_caps_the_estimate(self):
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), self.assertRaises(SystemExit):
            benchmark.main(["run", "--help"])
        text = " ".join(buffer.getvalue().split())
        self.assertIn("--max-usd", text)
        self.assertIn("estimate", text[text.index("--max-usd") :])

    def test_an_empty_model_list_is_refused(self):
        for configs in ([], ["", " "]):
            with self.assertRaises(SystemExit) as e:
                self.run_bench(configs=configs)
            self.assertIn("model", str(e.exception))
        self.assertFalse(os.path.exists(self.history))
        with self.assertRaises(SystemExit):
            benchmark.main(["run", "--pack", self.pack, "--models", ",", "--work", self.work])

    def test_fingerprinting_refuses_to_overwrite_without_force(self):
        with self.assertRaises(SystemExit):
            benchmark.fingerprint(self.work, csv_path=self.csv, hashes_path=self.hashes, out=self.out.append)
        self.assertEqual(benchmark.fingerprint(self.work, csv_path=self.csv, hashes_path=self.hashes, force=True, out=self.out.append), 6)


if __name__ == "__main__":
    unittest.main()

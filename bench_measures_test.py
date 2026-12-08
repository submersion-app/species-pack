#!/usr/bin/env python3
"""Unit tests for bench_measures.py: the comparison between the pack and a
cloud model on the same photos, its cross-fitted cut-offs, the second
opinion rule, and the cost figures."""

import importlib.util
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_spec = importlib.util.spec_from_file_location("bench_measures", os.path.join(_HERE, "bench_measures.py"))
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)

PRICE = {"input": 4.0, "output": 20.0, "batch_discount": 0.5}


def pack(named=False, confident=False, right=False, top_gbif_key=None):
    return {
        "named": named,
        "confident": confident,
        "top1_right": right,
        "top_gbif_key": top_gbif_key,
        "named_right": named and right,
        "confident_right": confident and right,
        "confident_wrong": confident and not right,
    }


def cloud(conf=0.5, right=False, status="ok", said="Chromis viridis", tokens_in=1000, tokens_out=500, batch=True):
    return {
        "said": said if status == "ok" else None,
        "confidence": conf if status == "ok" else None,
        "species_ok": right,
        "genus_ok": right,
        "status": status,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "batch": batch,
    }


def photo(i, p=None, c=None, group="fish", in_pack=True, side=200, created="2025-01-01"):
    return m.Photo(
        id=str(i),
        key=f"inaturalist_{i}",
        group=group,
        region="red-sea",
        created=created,
        page_url=f"https://www.inaturalist.org/observations/{i}",
        label="Chromis viridis",
        in_pack=in_pack,
        side=side,
        pack=p or pack(),
        cloud=c,
    )


class CutoffTests(unittest.TestCase):
    def test_folds_are_stable_and_about_even(self):
        folds = [m.fold_of(str(i)) for i in range(1000)]
        self.assertEqual(folds, [m.fold_of(str(i)) for i in range(1000)])
        self.assertTrue(400 <= sum(folds) <= 600)

    def test_the_coverage_cut_off_never_names_more_than_the_target(self):
        pairs = [(0.9, True), (0.9, False), (0.5, True), (0.1, True)]
        self.assertEqual(m.cutoff_for_coverage(pairs, 0.6), 0.9)
        self.assertEqual(m.cutoff_for_coverage(pairs, 0.75), 0.5)
        self.assertIsNone(m.cutoff_for_coverage(pairs, 0.3))

    def test_a_never_named_answer_is_never_counted(self):
        self.assertEqual(m.cutoff_for_coverage([(-1, False), (0.2, True)], 1.0), 0.2)

    def test_the_precision_cut_off_is_the_lowest_that_reaches_the_target(self):
        pairs = [(0.9, True), (0.8, True), (0.7, False), (0.6, True)]
        self.assertEqual(m.cutoff_for_precision(pairs, 0.75), 0.6)
        self.assertEqual(m.cutoff_for_precision(pairs, 0.9), 0.8)
        self.assertIsNone(m.cutoff_for_precision([(0.5, False)], 0.5))
        self.assertIsNone(m.cutoff_for_precision(pairs, None))

    def test_cross_fitting_never_chooses_on_a_photos_own_fold(self):
        photos = [photo(i) for i in range(40)]
        seen = []

        def choose(ps):
            seen.append({p.id for p in ps})
            return float(len(seen))

        cutoffs = m.cross_fit(photos, choose)
        for p in photos:
            chosen_on = seen[int(cutoffs[p.id]) - 1]
            self.assertNotIn(p.id, chosen_on)
            self.assertTrue(all(m.fold_of(i) != m.fold_of(p.id) for i in chosen_on))


class CompareTests(unittest.TestCase):
    def test_top1_compares_bare_answers_on_the_same_photos(self):
        photos = [
            photo(1, pack(right=True), cloud(0.2, right=True)),
            photo(2, pack(right=False), cloud(0.2, right=True)),
            photo(3, pack(right=True), cloud(0.9, right=False)),
            photo(4, pack(right=False), None),
        ]
        r = m.compare(photos, PRICE)
        self.assertEqual((r["photos"], r["answered"]), (4, 3))
        self.assertEqual((r["top1"]["pack"]["hits"], r["top1"]["cloud"]["hits"]), (2, 2))
        self.assertEqual(r["top1"]["p"], 1.0)

    def test_genus_top1_is_reported_for_both_sides(self):
        a = photo(1, dict(pack(), genus_right=True), cloud(0.5, right=False))
        a.cloud["genus_ok"] = True
        b = photo(2, dict(pack(), genus_right=False), cloud(0.5, right=False))
        b.cloud["genus_ok"] = False
        r = m.compare([a, b], PRICE)["top1_genus"]
        self.assertEqual((r["pack"]["hits"], r["cloud"]["hits"]), (1, 1))

    def test_a_photo_with_no_box_counts_as_unnamed_by_the_pack(self):
        photos = [photo(1, pack(), cloud(0.9, right=True), side=None)]
        r = m.compare(photos, PRICE)
        self.assertEqual(r["pack"]["coverage"]["hits"], 0)
        self.assertEqual(r["top1"]["pack"]["hits"], 0)
        self.assertIn("no box", m.breakdown(photos, m.size_key, PRICE))

    def test_refusals_and_errors_are_never_named(self):
        photos = [photo(1, pack(), cloud(status="refusal", right=False)), photo(2, pack(), None)]
        r = m.compare(photos, PRICE)
        self.assertEqual(r["confidently_wrong"]["cloud"]["hits"], 0)
        self.assertEqual(r["second_opinion"]["combined_coverage"]["hits"], 0)

    def test_confidently_wrong_counts_high_confidence_mistakes(self):
        photos = [
            photo(1, pack(named=True, confident=True, right=False), cloud(0.85, right=False)),
            photo(2, pack(named=True, confident=True, right=True), cloud(0.79, right=False)),
        ]
        r = m.compare(photos, PRICE)
        self.assertEqual((r["confidently_wrong"]["pack"]["hits"], r["confidently_wrong"]["cloud"]["hits"]), (1, 1))


class SecondOpinionTests(unittest.TestCase):
    def test_the_rule_keeps_confident_pack_names_and_uses_the_cloud_above_its_cut_off(self):
        a = photo(1, pack(named=True, confident=True, right=True), cloud(0.1, right=False))
        b = photo(2, pack(), cloud(0.9, right=True))
        c = photo(3, pack(named=True, right=True), cloud(0.2, right=False))
        d = photo(4, pack(), cloud(status="refusal"))
        cutoffs = {"1": 0.5, "2": 0.5, "3": 0.5, "4": 0.5}
        outcome = {p.id: m.second_opinion_outcome(p, cutoffs[p.id]) for p in (a, b, c, d)}
        self.assertEqual(outcome, {"1": ("pack", True), "2": ("cloud", True), "3": ("pack", True), "4": (None, False)})

    def test_no_cut_off_means_the_cloud_is_never_used(self):
        b = photo(2, pack(), cloud(0.99, right=True))
        self.assertEqual(m.second_opinion_outcome(b, None), (None, False))

    def test_extra_right_names_and_what_was_sent(self):
        photos = []
        for i in range(60):
            if i % 3 == 0:
                photos.append(photo(i, pack(named=True, confident=True, right=True), cloud(0.9, right=True)))
            elif i % 3 == 1:
                photos.append(photo(i, pack(named=True, right=False), cloud(0.9, right=True)))
            else:
                photos.append(photo(i, pack(), cloud(0.9, right=True)))
        whole = m.compare(photos, PRICE)
        r = whole["second_opinion"]
        self.assertAlmostEqual(whole["cost"]["per_extra_right_paid"], whole["cost"]["per_extra_right_list"] / 2)
        self.assertEqual(r["sent"], 40)
        self.assertEqual(r["extra_right"], 40)
        self.assertEqual(r["combined_precision"]["value"], 1.0)


class SharedCutoffTests(unittest.TestCase):
    def mixed(self):
        photos = []
        for i in range(60):
            if i < 8:
                # A small group where the pack names nothing: tuned on its
                # own, it would have no precision to match.
                photos.append(photo(i, pack(), cloud(0.9, right=True), group="crabs"))
            elif i % 2:
                photos.append(photo(i, pack(named=True, confident=True, right=True), cloud(0.9, right=True)))
            else:
                photos.append(photo(i, pack(named=True, right=False), cloud(0.9, right=True)))
        return photos

    def test_breakdowns_add_up_to_the_headline(self):
        photos = self.mixed()
        whole = m.compare(photos, PRICE)["second_opinion"]["extra_right"]
        parts = m.breakdown(photos, lambda p: p.group, PRICE)
        self.assertEqual(sum(g["second_opinion"]["extra_right"] for g in parts.values()), whole)

    def test_the_in_pack_view_uses_the_cut_offs_of_all_photos(self):
        photos = self.mixed()
        outside = [photo(100 + i, pack(), cloud(0.9, right=True), in_pack=False) for i in range(4)]
        both = m.compare_both(photos + outside, PRICE)
        alone = m.compare(photos + outside, PRICE)
        self.assertEqual(both["all"], alone)
        self.assertEqual(both["in_pack"]["second_opinion"]["extra_right"], alone["second_opinion"]["extra_right"] - 4)

    def test_the_second_opinion_cut_off_is_chosen_on_the_photos_it_is_used_on(self):
        # The cloud is right wherever the pack is confident and wrong
        # everywhere else: over all photos it looks as accurate as the pack,
        # but on the photos it would answer it is always wrong.
        photos = [
            photo(i, pack(named=True, confident=True, right=True), cloud(0.9, right=True))
            if i % 2
            else photo(i, pack(named=True, right=False), cloud(0.9, right=False))
            for i in range(40)
        ]
        r = m.compare(photos, PRICE)["second_opinion"]
        self.assertEqual(r["cloud_named"], 0)
        self.assertEqual(r["cloud_precision"]["n"], 0)


class CostTests(unittest.TestCase):
    def test_the_batch_discount_halves_what_is_paid(self):
        self.assertAlmostEqual(m.cost(1000, 500, PRICE, batch=False), 0.014)
        self.assertAlmostEqual(m.cost(1000, 500, PRICE, batch=True), 0.007)

    def test_cost_figures_per_photo_trip_and_extra_right(self):
        photos = [photo(i, pack(), cloud(0.9, right=True)) for i in range(4)]
        r = m.compare(photos, PRICE)["cost"]
        self.assertAlmostEqual(r["per_photo_list"], 0.014)
        self.assertAlmostEqual(r["per_photo_paid"], 0.007)
        self.assertAlmostEqual(r["per_trip_list"], 7.0)

    def test_second_opinion_cost_counts_only_the_photos_it_sends(self):
        confident = photo(1, pack(named=True, confident=True, right=True), cloud(0.9, right=True, tokens_in=250, tokens_out=0))
        sent = photo(2, pack(), cloud(0.9, right=True, tokens_in=2500, tokens_out=0))
        r = m.compare([confident, sent], PRICE)["cost"]
        self.assertAlmostEqual(r["second_opinion_per_photo_list"], 0.005)
        self.assertAlmostEqual(r["second_opinion_per_trip_list"], 2.5)

    def test_second_opinion_costs_are_also_given_at_the_price_paid(self):
        sent = photo(2, pack(), cloud(0.9, right=True, tokens_in=2500, tokens_out=0, batch=True))
        r = m.compare([sent], PRICE)["cost"]
        self.assertAlmostEqual(r["second_opinion_per_photo_paid"], 0.005)
        self.assertAlmostEqual(r["second_opinion_per_trip_paid"], 2.5)

    def test_no_gain_has_no_cost_per_extra_right(self):
        photos = [photo(i, pack(named=True, confident=True, right=True), cloud(0.9, right=True)) for i in range(4)]
        self.assertIsNone(m.compare(photos, PRICE)["cost"]["per_extra_right_list"])


class BreakdownTests(unittest.TestCase):
    def test_in_pack_is_reported_separately(self):
        photos = [photo(1, in_pack=True, c=cloud()), photo(2, in_pack=False, c=cloud())]
        both = m.compare_both(photos, PRICE)
        self.assertEqual((both["all"]["photos"], both["in_pack"]["photos"]), (2, 1))

    def test_leakage_needs_thirty_photos_each_side(self):
        before = [photo(i, c=cloud(), created="2025-01-01") for i in range(30)]
        after = [photo(100 + i, c=cloud(), created="2026-09-01") for i in range(29)]
        self.assertIsNone(m.leakage(before + after, "2026-06-01", PRICE))
        self.assertIsNone(m.leakage(before + after, None, PRICE))
        after.append(photo(200, c=cloud(), created="2026-09-01T10:00:00-04:00"))
        r = m.leakage(before + after, "2026-06-01", PRICE)
        self.assertEqual((r["before"]["photos"], r["after"]["photos"]), (30, 30))

    def test_lists_name_what_each_side_said(self):
        right = photo(1, pack(top_gbif_key=5), cloud(0.9, right=True))
        outside = photo(2, pack(), cloud(0.9, right=True), in_pack=False)
        out = m.lists([right, outside, photo(3, pack(right=True), cloud(0.9))])
        self.assertEqual([e["id"] for e in out["cloud_right_pack_wrong"]], ["1", "2"])
        self.assertEqual(out["cloud_right_pack_wrong"][0]["pack_said"], 5)
        self.assertEqual([e["id"] for e in out["not_in_pack_cloud_right"]], ["2"])

    def test_everyone_wrong_spans_every_model(self):
        wrong = photo(1, pack(), cloud(0.9, right=False))
        a = {"m1": [wrong, photo(2, pack(), cloud(right=True))], "m2": [wrong, photo(2, pack(), cloud(right=False))]}
        self.assertEqual([e["id"] for e in m.everyone_wrong(a)], ["1"])


if __name__ == "__main__":
    unittest.main()

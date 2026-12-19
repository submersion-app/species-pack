#!/usr/bin/env python3
"""Unit tests for people_score.py: counting the diver detector's marks
against judged labels, and choosing its numbers. Fixtures are counted by
hand."""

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


people_score = _load("people_score")
Counts = people_score.Counts


def _row(box, score, label, *, x=0.1, y=0.1, w=0.2, h=0.4, image="a.jpg"):
    return {"image": image, "box": box, "x": x, "y": y, "w": w, "h": h, "score": score, "label": label}


# Two boxes on one diver (0.9 diver, 0.8 duplicate shifted so their IoU is
# 0.75) and one other box elsewhere at 0.2.
FIX = {
    "a.jpg": [
        _row(0, 0.9, "diver"),
        _row(1, 0.8, "duplicate", x=0.1 + 0.2 / 7),
        _row(2, 0.2, "other", x=0.6, y=0.6, w=0.1, h=0.1),
    ]
}


def _curve(bar_at, found_at, *, low_share=0.8):
    """A curve where share reaches 0.9 at `bar_at[iou]` (never when None),
    with `found_at[iou]` divers found from there."""
    curve = {}
    for iou in people_score.IOUS:
        for s in people_score.SCORES:
            bar = bar_at.get(iou)
            if bar is not None and s >= bar:
                curve[(iou, s)] = Counts(100, 90, found_at[iou], 120)
            else:
                curve[(iou, s)] = Counts(100, int(low_share * 100), 95, 120)
    return curve


CURVE_FIX = _curve({0.5: 0.5, 0.6: 0.45, 0.7: 0.42}, {0.5: 40, 0.6: 45, 0.7: 50})
TIE_FIX = _curve({0.5: 0.5, 0.6: 0.42, 0.7: 0.44}, {0.5: 40, 0.6: 50, 0.7: 50})
LOW_FIX = _curve({}, {}, low_share=0.85)
LABELS_FIX = {
    "a.jpg": [_row(i, 0.9, "diver", x=0.3 * i, image="a.jpg") for i in range(3)],
    "b.jpg": [_row(0, 0.9, "diver", image="b.jpg")],
}


class CountsTests(unittest.TestCase):
    def test_threshold_then_suppression_then_cap(self):
        c = people_score.counts(FIX, {}, 0.3, 0.7)
        self.assertEqual((c.marks, c.real, c.found, c.people), (1, 1, 1, 1))
        c = people_score.counts(FIX, {}, 0.1, 0.8)
        self.assertEqual((c.marks, c.real), (3, 1))

    def test_the_cap_applies_after_suppression(self):
        c = people_score.counts(FIX, {}, 0.1, 0.8, max_boxes=1)
        self.assertEqual((c.marks, c.real), (1, 1))

    def test_misses_count_at_every_bar(self):
        c = people_score.counts(FIX, {"a.jpg": 2}, 0.95, 0.7)
        self.assertEqual(c.people, 3)
        self.assertEqual(c.found, 0)

    def test_an_image_with_only_misses_counts_its_people(self):
        c = people_score.counts(FIX, {"b.jpg": 1}, 0.3, 0.7)
        self.assertEqual(c.people, 2)

    def test_strays_are_counted_by_kind(self):
        self.assertEqual(people_score.strays(FIX, 0.1, 0.8), {"duplicate": 1, "gear": 0, "other": 1})


class ChooseTests(unittest.TestCase):
    def test_bar_is_lowest_score_at_ninety_percent(self):
        self.assertEqual(people_score.choose(CURVE_FIX, LABELS_FIX).score, 0.42)

    def test_iou_finding_most_divers_is_chosen(self):
        self.assertEqual(people_score.choose(CURVE_FIX, LABELS_FIX).iou, 0.7)

    def test_iou_tie_goes_to_point_seven(self):
        self.assertEqual(people_score.choose(TIE_FIX, LABELS_FIX).iou, 0.7)

    def test_max_boxes_rounds_up_to_four_with_floor_twelve(self):
        self.assertEqual(people_score.max_boxes_for(9), 12)
        self.assertEqual(people_score.max_boxes_for(13), 16)
        self.assertEqual(people_score.max_boxes_for(16), 16)
        self.assertEqual(people_score.choose(CURVE_FIX, LABELS_FIX).max_boxes, 12)

    def test_no_bar_when_share_never_reaches_target(self):
        with self.assertRaises(people_score.NoBar):
            people_score.choose(LOW_FIX, LABELS_FIX)


class ExcludedTests(unittest.TestCase):
    def test_error_lines_are_excluded_not_empty(self):
        self.assertEqual(people_score.excluded([{"path": "a", "error": "x"}, {"path": "b", "people": []}]), ["a"])

    def test_failed_images_leave_the_labels_and_misses(self):
        labelled = {"a.jpg": [{"label": "diver", "score": 0.9}], "b.jpg": [{"label": "diver", "score": 0.9}]}
        misses = {"a.jpg": 1, "b.jpg": 2}
        lab, mis = people_score.without(labelled, misses, ["/w/images/a.jpg"])
        self.assertEqual((list(lab), mis), (["b.jpg"], {"b.jpg": 2}))
        self.assertEqual(people_score.without(labelled, misses, None), (labelled, misses))

    def test_a_failed_people_model_is_excluded_too(self):
        self.assertEqual(people_score.excluded([{"path": "c", "peopleFailure": "x", "detections": []}]), ["c"])


class ReportTests(unittest.TestCase):
    def test_left_out_is_not_counted_without_results(self):
        text = people_score.report(people_score.Choice(0.42, 0.7, 12), {"public": CURVE_FIX}, None)
        self.assertIn("not counted", text)

    def test_report_states_the_choice_and_exclusions(self):
        choice = people_score.Choice(0.42, 0.7, 12)
        text = people_score.report(choice, {"public": CURVE_FIX}, ["x.jpg"], {"duplicate": 2, "gear": 1, "other": 3})
        self.assertIn("0.42", text)
        self.assertIn("1 image", text)
        self.assertIn("gear", text)


class OwnTests(unittest.TestCase):
    def test_own_report_names_no_file(self):
        text = people_score.own_report(people_score.Counts(40, 37, 30, 35), [])
        self.assertNotIn(".png", text)
        for suffix in (".mp4", ".mov", ".m4v"):
            self.assertNotIn(suffix, text.lower())
        self.assertNotIn("/", text.replace("n/a", ""))
        self.assertIn("37", text)

    def test_own_flags_fire_below_the_lines(self):
        flags = people_score.own_flags(people_score.Counts(10, 8, 5, 10), people_score.Counts(100, 92, 80, 100))
        self.assertEqual(len(flags), 2)

    def test_no_flags_when_own_frames_hold_up(self):
        self.assertEqual(people_score.own_flags(people_score.Counts(40, 37, 30, 35), people_score.Counts(100, 92, 80, 100)), [])

    def test_low_finding_is_no_flag_when_the_public_set_finds_no_more(self):
        flags = people_score.own_flags(people_score.Counts(10, 10, 5, 10), people_score.Counts(100, 92, 40, 100))
        self.assertEqual(flags, [])


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Measures the diver detector against judged labels and chooses its
numbers. Each image's boxes are read as the app reads them (score
threshold, then suppression best first, then the cap) for each
suppressIoU in IOUS and each score in SCORES, and counted:

- marks: the boxes left;
- real: those labelled diver (a duplicate suppression left is not real);
- found: people with a real mark (each person has one diver box, so this
  is the real marks);
- people: every diver box at any score, plus the people no box covers.

    people_score.py --labels L --misses M [--results R] [--choose] [--report OUT]

Standard library only, so its test runs in CI without the model tooling.
"""

import argparse
import json
import os
import sys
from collections import namedtuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bars  # noqa: E402
import boxes  # noqa: E402
import people_labels  # noqa: E402

TARGET = 0.90
SCORES = tuple(round(i / 100, 2) for i in range(10, 96))
IOUS = (0.5, 0.6, 0.7)
# The suppressIoU slice 1 shipped with, which wins a tie.
SHIPPED_IOU = 0.7
NO_CAP = 300

Counts = namedtuple("Counts", "marks real found people")
Choice = namedtuple("Choice", "score iou max_boxes")


class NoBar(Exception):
    """No score reaches TARGET real marks at any suppressIoU."""


def _kept(rows, score, iou, max_boxes=NO_CAP):
    above = [r for r in rows if r["score"] >= score]
    return boxes.merge([above], iou_threshold=iou, max_boxes=max_boxes)


def counts(labelled, misses, score, iou, max_boxes=NO_CAP):
    marks = real = people = 0
    for image in set(labelled) | set(misses):
        rows = labelled.get(image, [])
        kept = _kept(rows, score, iou, max_boxes)
        marks += len(kept)
        real += sum(r["label"] == "diver" for r in kept)
        people += sum(r["label"] == "diver" for r in rows) + misses.get(image, 0)
    return Counts(marks, real, real, people)


def strays(labelled, score, iou):
    """The marks left at a setting that are not divers, by label."""
    left = [r["label"] for rows in labelled.values() for r in _kept(rows, score, iou)]
    return {label: left.count(label) for label in people_labels.LABELS if label != "diver"}


def curve(labelled, misses):
    return {(iou, s): counts(labelled, misses, s, iou) for iou in IOUS for s in SCORES}


def _share(part, whole):
    return part / whole if whole else 0.0


def bar_at(curve_, iou):
    """The lowest score at which at least TARGET of the marks are real, or
    None."""
    for s in SCORES:
        c = curve_[(iou, s)]
        if c.marks and c.real / c.marks >= TARGET:
            return s
    return None


def max_boxes_for(most):
    """`most` rounded up to a multiple of 4, never below 12."""
    return max(12, -(-most // 4) * 4)


def choose(curve_, labelled):
    """The bar, suppressIoU and cap by the spec's rules: at each suppressIoU
    the lowest score with TARGET real marks; the suppressIoU finding the
    most divers there (a tie to SHIPPED_IOU, then to the looser); the cap
    from the most real divers in one image at that setting."""
    options = []
    for iou in IOUS:
        s = bar_at(curve_, iou)
        if s is not None:
            options.append((curve_[(iou, s)].found, iou == SHIPPED_IOU, iou, s))
    if not options:
        raise NoBar(f"no score reaches {TARGET:.0%} real marks")
    _, _, iou, score = max(options)
    most = max((sum(r["label"] == "diver" for r in _kept(rows, score, iou)) for rows in labelled.values()), default=0)
    return Choice(score, iou, max_boxes_for(most))


def excluded(results):
    """Images the tool could not read, or whose diver model failed: left out
    of every count, never read as having nobody in them."""
    return [r["path"] for r in results if "error" in r or "peopleFailure" in r]


def _interval(part, whole):
    low, high = bars.wilson(part, whole, bars.Z_TWO_SIDED)
    return f"{_share(part, whole):.1%} ({low:.1%} to {high:.1%})"


def report(choice, curves, excluded_, strays_=None, capped=None):
    """Markdown: the chosen numbers, each part's real and found shares at
    them with 95% Wilson intervals (from `capped`, each part's Counts with
    the chosen cap applied, when given), the curve around the bar, the
    stray marks by kind and how many images were left out (None: not
    counted)."""
    lines = [
        f"Chosen: scoreThreshold {choice.score:.2f}, suppressIoU {choice.iou}, maxBoxes {choice.max_boxes}.",
        "",
        "| Part | Marks | Real marks | Divers found |",
        "| --- | --- | --- | --- |",
    ]
    for part, c_ in curves.items():
        c = (capped or {}).get(part) or c_[(choice.iou, choice.score)]
        lines.append(f"| {part} | {c.marks} | {_interval(c.real, c.marks)} | {_interval(c.found, c.people)} |")
    first = next(iter(curves.values()))
    lines += ["", f"Around the bar, suppressIoU {choice.iou}:", "", "| Score | Marks | Real | Found |", "| --- | --- | --- | --- |"]
    for s in SCORES:
        if abs(s - choice.score) <= 0.05 + 1e-9:
            c = first[(choice.iou, s)]
            lines.append(f"| {s:.2f} | {c.marks} | {_share(c.real, c.marks):.1%} | {_share(c.found, c.people):.1%} |")
    if strays_ is not None:
        lines += ["", "Stray marks left at the bar: " + ", ".join(f"{k} {v}" for k, v in strays_.items()) + "."]
    if excluded_ is None:
        lines += ["", "Left out: not counted (give the vision tool's results with --results)."]
    else:
        n = len(excluded_)
        lines += ["", f"Left out: {n} image{'' if n == 1 else 's'} the tool could not read or whose diver model failed."]
    return "\n".join(lines) + "\n"


# Escalation lines for the maintainer's frames (spec section 4).
OWN_MIN_FOUND = 0.75


def own_flags(own, public):
    """The escalation rules the maintainer's frames trip, as sentences:
    real marks below TARGET, or fewer than OWN_MIN_FOUND of divers found
    while the public set finds more."""
    flags = []
    if _share(own.real, own.marks) < TARGET:
        flags.append(f"real marks {_share(own.real, own.marks):.1%}, below {TARGET:.0%}")
    own_found, public_found = _share(own.found, own.people), _share(public.found, public.people)
    if own_found < OWN_MIN_FOUND and public_found > own_found:
        flags.append(f"divers found {own_found:.1%}, below {OWN_MIN_FOUND:.0%} while the public set finds {public_found:.1%}")
    return flags


def own_report(counts, flags):
    """The maintainer's frames as totals only: no file, folder or frame is
    named."""
    lines = [
        f"Marks {counts.marks}, real {counts.real} ({_interval(counts.real, counts.marks)}).",
        f"Divers {counts.people}, found {counts.found} ({_interval(counts.found, counts.people)}).",
        "Escalation: " + ("; ".join(flags) if flags else "none") + ".",
    ]
    return "\n".join(lines) + "\n"


def _left_out(results_path):
    """The images a results file leaves out, or None without one."""
    if not results_path:
        return None
    with open(results_path, encoding="utf-8") as fh:
        return excluded([json.loads(line) for line in fh if line.strip()])


def without(labelled, misses, left_out):
    """The labels and misses less the images a results file left out
    (`left_out`, paths, or None without one): a failed image is counted
    nowhere, never as an image with nobody in it."""
    if not left_out:
        return labelled, misses
    gone = {os.path.basename(p) for p in left_out}
    return (
        {k: v for k, v in labelled.items() if k not in gone},
        {k: v for k, v in misses.items() if k not in gone},
    )


def _parts(labelled, misses):
    """The public set split into photos (.jpg) and video frames (.png)."""
    def part(suffix):
        return (
            {k: v for k, v in labelled.items() if k.endswith(suffix)},
            {k: v for k, v in misses.items() if k.endswith(suffix)},
        )

    return {"photos": part(".jpg"), "frames": part(".png")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", required=True)
    parser.add_argument("--misses", required=True)
    parser.add_argument("--results", help="the vision tool's JSON lines, to count the images left out")
    parser.add_argument("--choose", action="store_true", help="choose the numbers and report at them; without it, print each suppressIoU's bar")
    parser.add_argument("--report")
    parser.add_argument("--own", nargs=2, metavar=("LABELS", "MISSES"), help="the maintainer's frames, reported as totals at the chosen numbers")
    parser.add_argument("--own-results", help="the vision tool's JSON lines for the maintainer's frames")
    args = parser.parse_args(argv)
    labelled = people_labels.read_labels(args.labels)
    misses = people_labels.read_misses(args.misses)
    left_out = _left_out(args.results)
    labelled, misses = without(labelled, misses, left_out)
    curves = {"public": curve(labelled, misses)}
    parts = {"public": (labelled, misses), **_parts(labelled, misses)}
    for name, (lab, mis) in parts.items():
        if name != "public":
            curves[name] = curve(lab, mis)
    if not args.choose:
        for iou in IOUS:
            s = bar_at(curves["public"], iou)
            print(f"suppressIoU {iou}: " + (f"bar {s:.2f}, {curves['public'][(iou, s)]}" if s is not None else "no bar"))
        return 0
    try:
        choice = choose(curves["public"], labelled)
    except NoBar as e:
        print(f"NoBar: {e}")
        return 1
    capped = {n: counts(lab, mis, choice.score, choice.iou, choice.max_boxes) for n, (lab, mis) in parts.items()}
    text = report(choice, curves, left_out, strays(labelled, choice.score, choice.iou), capped)
    print(text)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            fh.write(text)
    c = curves["public"][(choice.iou, choice.score)]
    if args.own:
        own_left = _left_out(args.own_results)
        own_labels, own_misses = without(
            people_labels.read_labels(args.own[0]), people_labels.read_misses(args.own[1]), own_left
        )
        own = counts(own_labels, own_misses, choice.score, choice.iou, choice.max_boxes)
        flags = own_flags(own, c)
        print("Maintainer's frames:\n" + own_report(own, flags))
        print("Left out of the maintainer's frames: " + ("not counted" if own_left is None else str(len(own_left))) + ".")
        if flags:
            print("WARNING: an escalation rule fires; take both results to the maintainer")
    if _share(c.found, c.people) < 0.70:
        print("WARNING: the bar finds fewer than 7 in 10 divers; take this to the maintainer")
    return 0


if __name__ == "__main__":
    sys.exit(main())

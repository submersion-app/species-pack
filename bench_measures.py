#!/usr/bin/env python3
"""The cloud model benchmark's numbers: the pack and one cloud model
configuration on the same photos, compared top-1, at matched coverage, at
matched precision, on confident mistakes, and as a second opinion, with
what the cloud model costs.

A cloud model's confidence cut-offs are never chosen on the photos they
are scored on: the photos fall in two fixed folds, each fold's cut-off is
chosen on the other, and the two are pooled (cross-fitting).

Standard library only.
"""

import hashlib
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bars  # noqa: E402
import metrics  # noqa: E402

CONFIDENT = 0.8
TRIP_PHOTOS = 500
LEAKAGE_MIN = 30
CURVE = [round(i * 0.05, 2) for i in range(21)]


@dataclass(frozen=True)
class Photo:
    id: str
    key: str
    group: str
    region: str
    created: str
    page_url: str
    label: str
    in_pack: bool
    side: int | None
    pack: dict
    cloud: dict | None


def fold_of(photo_id):
    return int(hashlib.sha256(photo_id.encode("utf-8")).hexdigest(), 16) % 2


def confidence(p):
    """The cloud model's confidence, or -1 when it gave no usable answer:
    no answer stored, a refusal, or a cut-off answer is never named."""
    c = p.cloud
    if not c or c.get("status") != "ok" or c.get("confidence") is None:
        return -1.0
    return float(c["confidence"])


def cloud_right(p):
    return bool(p.cloud and p.cloud.get("status") == "ok" and p.cloud.get("species_ok"))


def _pairs(photos):
    return [(confidence(p), cloud_right(p)) for p in photos]


def _levels(pairs):
    return sorted({c for c, _ in pairs if c >= 0}, reverse=True)


def cutoff_for_coverage(pairs, coverage):
    """The lowest confidence whose named share is at most `coverage`;
    None when even the surest answers name more than that."""
    if not pairs or coverage is None:
        return None
    best = None
    for c in _levels(pairs):
        if sum(1 for x, _ in pairs if x >= c) / len(pairs) <= coverage:
            best = c
        else:
            break
    return best


def cutoff_for_precision(pairs, precision):
    """The lowest confidence whose named answers are right at least
    `precision` of the time; None when no confidence reaches it."""
    if precision is None:
        return None
    best = None
    for c in _levels(pairs):
        named = [ok for x, ok in pairs if x >= c]
        if sum(named) / len(named) >= precision:
            best = c
    return best


def cross_fit(photos, choose):
    """Each photo's cut-off, chosen by `choose` on the other fold only."""
    out = {}
    for fold in (0, 1):
        others = [p for p in photos if fold_of(p.id) != fold]
        cutoff = choose(others)
        for p in photos:
            if fold_of(p.id) == fold:
                out[p.id] = cutoff
    return out


def _pack_coverage(photos):
    return sum(p.pack["named"] for p in photos) / len(photos) if photos else None


def _pack_precision(photos):
    named = sum(p.pack["named"] for p in photos)
    return sum(p.pack["named_right"] for p in photos) / named if named else None


def _named(p, cutoff):
    return cutoff is not None and confidence(p) >= cutoff


def second_opinion_outcome(p, cutoff):
    """Who names photo `p` and whether rightly: the pack when it is
    confident; else the cloud model when it clears `cutoff` (its second
    opinion cut-off, from cutoffs()); else the pack's suggestion; else
    nobody."""
    if p.pack["confident"]:
        return ("pack", bool(p.pack["top1_right"]))
    if _named(p, cutoff):
        return ("cloud", cloud_right(p))
    if p.pack["named"]:
        return ("pack", bool(p.pack["top1_right"]))
    return (None, False)


def cost(tokens_in, tokens_out, price, batch):
    full = (tokens_in * price["input"] + tokens_out * price["output"]) / 1e6
    return full * price["batch_discount"] if batch else full


def _rate(hits, n):
    return metrics.rate(hits, n).__dict__


def _paired(a, b):
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    return bars.mcnemar_p(only_a, only_b)


def cutoffs(photos):
    """Every photo's cross-fitted cut-offs, chosen once on all compared
    photos so that every subset (a group, a region, the species the pack
    carries) is scored by the rule the app would run:

    - `coverage`: the cloud names the same share as the pack;
    - `precision`: the cloud's names are as accurate as the pack's;
    - `second`: the same target as `precision`, chosen only on the photos
      the second opinion asks the cloud about (the pack not confident),
      since those are harder than the rest."""
    return {
        "coverage": cross_fit(photos, lambda ps: cutoff_for_coverage(_pairs(ps), _pack_coverage(ps))),
        "precision": cross_fit(photos, lambda ps: cutoff_for_precision(_pairs(ps), _pack_precision(ps))),
        "second": cross_fit(
            photos, lambda ps: cutoff_for_precision(_pairs([p for p in ps if not p.pack["confident"]]), _pack_precision(ps))
        ),
    }


def compare(photos, price, cuts=None):
    """The comparison on `photos`, with cut-offs from `cuts` (cutoffs() of
    the whole compared set) or, when not given, chosen on `photos`."""
    cuts = cuts or cutoffs(photos)
    n = len(photos)
    answered = [p for p in photos if p.cloud]
    pack_top1 = [bool(p.pack["top1_right"]) for p in photos]
    cloud_top1 = [cloud_right(p) for p in photos]

    def matched(kind):
        named = [_named(p, cuts[kind][p.id]) for p in photos]
        right = sum(1 for p, x in zip(photos, named) if x and cloud_right(p))
        return {"coverage": _rate(sum(named), n), "precision": _rate(right, sum(named))}

    outcomes = [second_opinion_outcome(p, cuts["second"][p.id]) for p in photos]
    cloud_named = sum(1 for who, _ in outcomes if who == "cloud")
    cloud_named_right = sum(1 for who, right in outcomes if who == "cloud" and right)
    combined_right = [right for _, right in outcomes]
    pack_named_right = [bool(p.pack["named_right"]) for p in photos]
    sent = sum(1 for p in photos if not p.pack["confident"])
    extra_right = sum(combined_right) - sum(pack_named_right)

    sent_answered = [p for p in answered if not p.pack["confident"]]
    sent_cost_list = sum(cost(p.cloud["tokens_in"], p.cloud["tokens_out"], price, False) for p in sent_answered)
    sent_cost_paid = sum(cost(p.cloud["tokens_in"], p.cloud["tokens_out"], price, bool(p.cloud.get("batch"))) for p in sent_answered)
    pack_genus = [bool(p.pack.get("genus_right", p.pack["top1_right"])) for p in photos]
    cloud_genus = [bool(p.cloud and p.cloud.get("status") == "ok" and p.cloud.get("genus_ok")) for p in photos]
    per_photo_list = sum(cost(p.cloud["tokens_in"], p.cloud["tokens_out"], price, False) for p in answered) / len(answered) if answered else 0.0
    per_photo_paid = (
        sum(cost(p.cloud["tokens_in"], p.cloud["tokens_out"], price, bool(p.cloud.get("batch"))) for p in answered) / len(answered)
        if answered
        else 0.0
    )

    curve = []
    for c in CURVE:
        named = [p for p in photos if confidence(p) >= c]
        curve.append(
            {
                "cutoff": c,
                "coverage": len(named) / n if n else 0.0,
                "precision": sum(cloud_right(p) for p in named) / len(named) if named else None,
            }
        )

    return {
        "photos": n,
        "answered": len(answered),
        "pack": {
            "coverage": _rate(sum(p.pack["named"] for p in photos), n),
            "precision": _rate(sum(pack_named_right), sum(p.pack["named"] for p in photos)),
        },
        "top1": {"pack": _rate(sum(pack_top1), n), "cloud": _rate(sum(cloud_top1), n), "p": _paired(pack_top1, cloud_top1)},
        "top1_genus": {"pack": _rate(sum(pack_genus), n), "cloud": _rate(sum(cloud_genus), n), "p": _paired(pack_genus, cloud_genus)},
        "matched_coverage": matched("coverage"),
        "matched_precision": matched("precision"),
        "confidently_wrong": {
            "pack": _rate(sum(bool(p.pack["confident_wrong"]) for p in photos), n),
            "cloud": _rate(sum(1 for p in photos if confidence(p) >= CONFIDENT and not cloud_right(p)), n),
        },
        "second_opinion": {
            "sent": sent,
            "combined_coverage": _rate(sum(1 for who, _ in outcomes if who), n),
            "combined_precision": _rate(sum(combined_right), sum(1 for who, _ in outcomes if who)),
            "extra_right": extra_right,
            "cloud_named": cloud_named,
            "cloud_precision": _rate(cloud_named_right, cloud_named),
            "p": _paired(combined_right, pack_named_right),
        },
        "curve": curve,
        "cost": {
            "per_photo_list": per_photo_list,
            "per_photo_paid": per_photo_paid,
            "per_trip_list": per_photo_list * TRIP_PHOTOS,
            # The second opinion asks only about the photos the pack is not
            # confident about, so its cost is theirs alone.
            "second_opinion_per_photo_list": sent_cost_list / n if n else 0.0,
            "second_opinion_per_trip_list": sent_cost_list / n * TRIP_PHOTOS if n else 0.0,
            "per_extra_right_list": sent_cost_list / extra_right if extra_right > 0 else None,
            "second_opinion_per_photo_paid": sent_cost_paid / n if n else 0.0,
            "second_opinion_per_trip_paid": sent_cost_paid / n * TRIP_PHOTOS if n else 0.0,
            "per_extra_right_paid": sent_cost_paid / extra_right if extra_right > 0 else None,
        },
    }


def compare_both(photos, price, cuts=None):
    cuts = cuts or cutoffs(photos)
    return {"all": compare(photos, price, cuts), "in_pack": compare([p for p in photos if p.in_pack], price, cuts)}


def size_key(p):
    return "no box" if p.side is None else metrics.size_bucket(p.side)


def breakdown(photos, key, price, cuts=None):
    cuts = cuts or cutoffs(photos)
    groups = {}
    for p in photos:
        groups.setdefault(key(p), []).append(p)
    return {k: compare(groups[k], price, cuts) for k in sorted(groups)}


def leakage(photos, cutoff_date, price, cuts=None):
    """The comparison on photos taken on or after the model's training
    cutoff and on the rest, when each side has at least LEAKAGE_MIN."""
    if not cutoff_date:
        return None
    after = [p for p in photos if p.created[:10] >= cutoff_date]
    before = [p for p in photos if p.created[:10] < cutoff_date]
    if len(after) < LEAKAGE_MIN or len(before) < LEAKAGE_MIN:
        return None
    cuts = cuts or cutoffs(photos)
    return {"cutoff": cutoff_date, "before": compare(before, price, cuts), "after": compare(after, price, cuts)}


def _entry(p):
    return {
        "id": p.id,
        "key": p.key,
        "label": p.label,
        "group": p.group,
        "page_url": p.page_url,
        "pack_said": p.pack.get("top_gbif_key"),
        "cloud_said": p.cloud.get("said") if p.cloud else None,
        "confidence": p.cloud.get("confidence") if p.cloud else None,
    }


def lists(photos):
    ordered = sorted(photos, key=lambda p: p.id)
    return {
        "cloud_right_pack_wrong": [_entry(p) for p in ordered if cloud_right(p) and not p.pack["top1_right"]],
        "not_in_pack_cloud_right": [_entry(p) for p in ordered if cloud_right(p) and not p.in_pack],
    }


def everyone_wrong(photos_by_config):
    """Photos the pack and every configuration got wrong, top-1: hard
    photos, or wrong labels in the test set."""
    configs = list(photos_by_config.values())
    if not configs:
        return []
    right_somewhere = {p.id for ps in configs for p in ps if cloud_right(p) or p.pack["top1_right"]}
    return [_entry(p) for p in sorted(configs[0], key=lambda p: p.id) if p.id not in right_somewhere]

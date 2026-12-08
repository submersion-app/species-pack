#!/usr/bin/env python3
"""The cloud model benchmark's output: one run's report (build folder, not
committed), the history record each full run appends to the committed
benchmarks/history.jsonl, and benchmarks/README.md drawn from it.

The history is split into series: a run belongs to the series of its test
set, prompt version and grading version, and a change to any of them
starts a new table, so no trend line crosses a change of meaning.

Standard library only.
"""

import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
HISTORY = os.path.join(HERE, "benchmarks", "history.jsonl")
HISTORY_PAGE = os.path.join(HERE, "benchmarks", "README.md")


def testset_fingerprint(csv_path):
    with open(csv_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def headline(figures):
    """The figures a history record keeps from one compare(): each matched
    comparison with the coverage and precision it reached, the pack's own,
    and the whole second opinion."""
    return {
        "photos": figures["photos"],
        "answered": figures["answered"],
        "pack_coverage": figures["pack"]["coverage"],
        "pack_precision": figures["pack"]["precision"],
        "top1_pack": figures["top1"]["pack"],
        "top1_cloud": figures["top1"]["cloud"],
        "top1_p": figures["top1"]["p"],
        "top1_genus": figures["top1_genus"],
        "matched_coverage": figures["matched_coverage"],
        "matched_precision": figures["matched_precision"],
        "confidently_wrong_pack": figures["confidently_wrong"]["pack"],
        "confidently_wrong_cloud": figures["confidently_wrong"]["cloud"],
        "second_opinion": figures["second_opinion"],
        "cost": figures["cost"],
    }


def history_record(meta, figures_both):
    return {**meta, "figures": {k: headline(v) for k, v in figures_both.items()}}


def series_key(record):
    return (record["testset"], record["prompt_version"], record["grading_version"])


def read_history(path=HISTORY):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_history(record, path=HISTORY):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def pct(rate):
    if rate is None or not rate.get("n"):
        return "n/a"
    return f"{rate['value']:.0%} ({rate['low']:.0%}-{rate['high']:.0%})"


def money(x, places=4):
    return "n/a" if x is None else f"${x:.{places}f}"


def render_history(records):
    series = {}
    for rec in records:
        series.setdefault(series_key(rec), []).append(rec)
    order = sorted(series, key=lambda k: max(r["date"] for r in series[k]), reverse=True)
    lines = [
        "# Cloud model benchmark history",
        "",
        "One row per full benchmark run (`benchmark.py run` without `--limit`), on",
        "the held-out underwater test photos, for photos of every species. Generated",
        "from `history.jsonl`; do not edit by hand.",
        "",
    ]
    for testset, prompt, grading in order:
        lines += [
            f"## Series: test set {testset[:12]}, prompt {prompt}, grading {grading}",
            "",
            "| Date | Model | On-device pack | Answered | Top-1 on-device | Top-1 cloud | Extra right (second opinion) | $/photo (list) | $ per extra right |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for rec in sorted(series[(testset, prompt, grading)], key=lambda r: (r["date"], r["config"])):
            f = rec["figures"]["all"]
            lines.append(
                f"| {rec['date']} | {rec['config']} | {rec['pack_version']} | {f['answered']}/{f['photos']} | {pct(f['top1_pack'])} | "
                f"{pct(f['top1_cloud'])} | {f['second_opinion']['extra_right']} | {money(f['cost']['per_photo_list'])} | "
                f"{money(f['cost']['per_extra_right_list'], 3)} |"
            )
        lines.append("")
    return "\n".join(lines)


def _pair(rates):
    return f"{pct(rates['coverage'])}, {pct(rates['precision'])}"


def _summary_tables(results, which):
    accuracy = [
        "| Model | Photos | Answered | Top-1 on-device | Top-1 cloud | p | Top-1 genus, on-device / cloud | On-device coverage | On-device precision | At on-device coverage: cloud coverage, precision | At on-device precision: cloud coverage, precision | Confidently wrong, on-device / cloud |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    second = [
        "| Model | Sent to cloud | Second opinion coverage | Second opinion precision | Cloud names' precision | Extra right | p | $/photo list | $/photo paid | $ per 500-photo trip | $ per trip, second opinion | $ per trip, second opinion, paid | $ per extra right | $ per extra right, paid |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for res in results:
        f = res["figures"][which]
        so, cost = f["second_opinion"], f["cost"]
        accuracy.append(
            f"| {res['config']} | {f['photos']} | {f['answered']} | {pct(f['top1']['pack'])} | {pct(f['top1']['cloud'])} | "
            f"{f['top1']['p']:.3f} | {pct(f['top1_genus']['pack'])} / {pct(f['top1_genus']['cloud'])} | {pct(f['pack']['coverage'])} | {pct(f['pack']['precision'])} | "
            f"{_pair(f['matched_coverage'])} | {_pair(f['matched_precision'])} | "
            f"{pct(f['confidently_wrong']['pack'])} / {pct(f['confidently_wrong']['cloud'])} |"
        )
        second.append(
            f"| {res['config']} | {so['sent']} | {pct(so['combined_coverage'])} | {pct(so['combined_precision'])} | "
            f"{pct(so['cloud_precision'])} | {so['extra_right']} | {so['p']:.3f} | {money(cost['per_photo_list'])} | "
            f"{money(cost['per_photo_paid'])} | {money(cost['per_trip_list'], 2)} | {money(cost['second_opinion_per_trip_list'], 2)} | "
            f"{money(cost['second_opinion_per_trip_paid'], 2)} | {money(cost['per_extra_right_list'], 3)} | "
            f"{money(cost['per_extra_right_paid'], 3)} |"
        )
    return ["### Accuracy", "", *accuracy, "", "### Second opinion and cost", "", *second, ""]


def _cell(value):
    """`value` as one Markdown table cell: a model's answer can hold a pipe
    or a line break, which would split the row."""
    return " ".join(str(value).split()).replace("|", "\\|")


def _photo_list(entries):
    if not entries:
        return ["None.", ""]
    lines = ["| Photo | Label | Group | On-device said (GBIF key) | Cloud said | Confidence |", "| --- | --- | --- | --- | --- | --- |"]
    for e in entries:
        conf = "n/a" if e["confidence"] is None else f"{e['confidence']:.2f}"
        lines.append(
            f"| [{e['key']}]({e['page_url']}) | {_cell(e['label'])} | {_cell(e['group'])} | {e['pack_said']} | "
            f"{_cell(e['cloud_said'])} | {conf} |"
        )
    return lines + [""]


def render_report(meta, results, everyone_wrong):
    """The run's report: `results` holds, per model configuration, its
    `config`, `figures` (compare_both), `breakdowns` (name to breakdown),
    `leakage` and `lists`."""
    trial = f" Trial run of {meta['limit']} photos, not added to the history." if meta.get("limit") else ""
    lines = [
        f"# Cloud model benchmark, {meta['date']}",
        "",
        f"On-device model: species pack {meta['pack_version']}, setup {meta['pack_setup']}, as the app runs it. "
        f"Test set {meta['testset'][:12]}, prompt {meta['prompt_version']}, "
        f"grading {meta['grading_version']}. {meta['photos_left_out']} photos left out (missing, changed, never "
        f"fingerprinted or not an image a model reads).{trial}",
        "",
        "Rates carry 95% intervals. p is the paired test between the on-device model and the cloud model on the same photos. "
        "The second opinion keeps the on-device model's confident names and uses the cloud model's answer for the rest only "
        "when it is at least as accurate as the on-device model's names.",
        "",
        "Matched comparisons show the coverage and precision the cloud model actually reached: confidences come in steps, "
        "so a cut-off matched to the on-device model's coverage can name fewer photos. Cloud names' precision is the precision of the "
        "names the second opinion takes from the cloud model alone.",
        "",
        "## All photos",
        "",
        *_summary_tables(results, "all"),
        "## Species the on-device pack carries",
        "",
        *_summary_tables(results, "in_pack"),
    ]
    for res in results:
        lines += [f"## {res['config']}", ""]
        for name, groups in res["breakdowns"].items():
            lines += [
                f"### By {name}",
                "",
                f"| {name.capitalize()} | Photos | Top-1 on-device | Top-1 cloud | On-device coverage, precision | Second opinion coverage, precision | Extra right |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
            for k, f in groups.items():
                so = f["second_opinion"]
                lines.append(
                    f"| {k} | {f['photos']} | {pct(f['top1']['pack'])} | {pct(f['top1']['cloud'])} | {_pair(f['pack'])} | "
                    f"{pct(so['combined_coverage'])}, {pct(so['combined_precision'])} | {so['extra_right']} |"
                )
            lines.append("")
        lines += ["### Coverage and precision by confidence", "", "| Cut-off | Coverage | Precision |", "| --- | --- | --- |"]
        for point in res["figures"]["all"]["curve"]:
            prec = "n/a" if point["precision"] is None else f"{point['precision']:.0%}"
            lines.append(f"| {point['cutoff']:.2f} | {point['coverage']:.0%} | {prec} |")
        lines.append("")
        lines += ["### Photos taken after the training cutoff", ""]
        leak = res["leakage"]
        if leak is None:
            lines += ["Not measured: no training cutoff recorded, or fewer than 30 photos on a side.", ""]
        else:
            lines += [
                f"Cutoff {leak['cutoff']}: top-1 cloud {pct(leak['before']['top1']['cloud'])} before, "
                f"{pct(leak['after']['top1']['cloud'])} after (on-device {pct(leak['before']['top1']['pack'])} and "
                f"{pct(leak['after']['top1']['pack'])}).",
                "",
            ]
        lines += ["### Cloud right, on-device wrong", "", *_photo_list(res["lists"]["cloud_right_pack_wrong"])]
        lines += ["### Species the on-device pack does not carry, cloud right", "", *_photo_list(res["lists"]["not_in_pack_cloud_right"])]
    lines += ["## Everyone wrong", "", "The on-device model and every cloud model got these wrong: hard photos, or wrong labels.", "", *_photo_list(everyone_wrong)]
    return "\n".join(lines)

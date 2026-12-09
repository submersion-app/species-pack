#!/usr/bin/env python3
"""The cloud model benchmark: asks cloud vision models to name the species
in the held-out underwater test photos, compares them with the pack on the
same photos, and reports accuracy beside cost
(submersion docs/design/specs/2026-12-07-marine-life-cloud-model-benchmark-design.md).

    python -I benchmark.py fingerprint
    python -I benchmark.py run --pack PACK --models claude:claude-haiku-5-5,claude:claude-opus-5-5 [--limit 60]
    python -I benchmark.py report --pack PACK --models claude:claude-opus-5-5

Before the first run: fetch the photos (fetch_testset.py photos-from-csv),
score the pack (score.py --pack PACK), then fingerprint the photos. A run
prints its estimated cost and asks before any paid call. Full runs use
batches (half price, within a day) and add to the committed history;
`--limit` trials ask directly and do not. Answers are stored, so a rerun
pays only for what is new. Developer-run only.
"""

import argparse
import concurrent.futures
import datetime
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app_repo  # noqa: E402
import bench_answers  # noqa: E402
import bench_grading  # noqa: E402
import bench_measures  # noqa: E402
import bench_photos  # noqa: E402
import bench_providers  # noqa: E402
import bench_report  # noqa: E402
import gate  # noqa: E402
import testset  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "testdata", "accuracy_set.csv")
PRICES = os.path.join(HERE, "benchmarks", "prices.json")
DEFAULT_WORK = os.path.join(app_repo.BUILD, "species_accuracy_work")
ESTIMATE_IN, ESTIMATE_OUT = 1600, 800
POLL_SECONDS = 60
WORKERS = 4
PACK_FIELDS = ("named", "confident", "top1_right", "top_gbif_key", "in_pack", "side")


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pack_side(pack, work):
    """The pack's version, the setup it ships, and that setup's per-photo
    entries from score.py's last run on this pack."""
    manifest = _read_json(os.path.join(pack, "manifest.json"))
    results = _read_json(os.path.join(work, "results.json"))
    version = manifest["packVersion"]
    if results.get("pack") != version:
        raise SystemExit(f"score.py's results are for pack {results.get('pack')}, not {version}: run score.py --pack on this pack first")
    # As gate.py reads a pack: its version alone does not tell a stale run
    # from this one, and a pack manifest names its detectors and crop fit
    # in `detectors` (or a format 1 `detector`) and `classifier`.
    gate.confirm_scored(results, manifest, "pack")
    setup = gate.pack_set_key(manifest)
    per_photo = _read_json(os.path.join(work, "per_photo.json"))
    if setup not in per_photo:
        raise SystemExit(f"score.py did not score {setup}, the setup this pack ships; it scored {', '.join(sorted(per_photo))}")
    entries = per_photo[setup]
    if any(not all(f in e for f in PACK_FIELDS) for e in entries.values()):
        raise SystemExit("per_photo.json lacks the pack's per-photo answers: rerun score.py with this version of it")
    return version, setup, entries


def _estimate(stored, n, price, batch):
    if stored:
        tin = sum(r["tokens_in"] for r in stored.values()) / len(stored)
        tout = sum(r["tokens_out"] for r in stored.values()) / len(stored)
    else:
        tin, tout = ESTIMATE_IN, ESTIMATE_OUT
    return n * bench_measures.cost(tin, tout, price, batch)


def _store(path, key, sha, result, batch, slug, errors, out):
    if isinstance(result, bench_providers.Answer):
        bench_answers.append_answer(path, key, sha, result, batch=batch)
    else:
        errors.append((key, sha))
        out(f"{slug}: {key} failed, will be asked again: {result}")


def _collect(provider, config, path, pending_file, batch_ids, items, sleep, slug, errors, out):
    while True:
        states = [provider.batch_state(b) for b in batch_ids]
        if all(s == "ended" for s in states):
            break
        out(f"{slug}: waiting for {sum(s != 'ended' for s in states)} of {len(batch_ids)} batches")
        sleep(POLL_SECONDS)
    answers = {}
    for b in batch_ids:
        answers.update(provider.batch_answers(b))
    for cid, (key, sha) in items.items():
        _store(path, key, sha, answers.get(cid, RuntimeError("no result in the batch")), True, slug, errors, out)
    bench_answers.clear_pending(pending_file)


def _ask_direct(provider, config, todo, path, photo_dir, slug, errors, out):
    lock = threading.Lock()

    def one(item):
        row, sha = item
        key = bench_photos.photo_key(row)
        with open(bench_photos.photo_path(photo_dir, row), "rb") as f:
            image = f.read()
        try:
            result = provider.ask(config, row, image)
        # Reported, and asked again next run.
        except Exception as e:  # noqa: BLE001
            result = e
        with lock:
            _store(path, key, sha, result, False, slug, errors, out)

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(one, todo))


def _pack_genus_right(entry, row, grader):
    """Whether the pack's top candidate is in the label's genus, graded
    through GBIF as the cloud's answers are."""
    if entry["top1_right"]:
        return True
    if entry.get("top_gbif_key") is None:
        return False
    return grader.truth(str(entry["top_gbif_key"]))[1] == grader.truth(row["gbif_key"])[1]


def _cloud(record, row, grader):
    if record is None:
        return None
    species_ok, genus_ok = grader.grade(row["gbif_key"], record["name"]) if record["status"] == "ok" else (False, False)
    return {
        "said": record["name"],
        "confidence": record["confidence"],
        "species_ok": species_ok,
        "genus_ok": genus_ok,
        "status": record["status"],
        "tokens_in": record["tokens_in"],
        "tokens_out": record["tokens_out"],
        "batch": record["batch"],
    }


def run(
    pack,
    configs,
    work=DEFAULT_WORK,
    *,
    limit=None,
    direct=False,
    max_usd=None,
    yes=False,
    offline=False,
    csv_path=CSV,
    hashes_path=bench_photos.PHOTO_HASHES,
    prices_path=PRICES,
    root=bench_answers.ROOT,
    gbif_cache=bench_grading.CACHE,
    history=bench_report.HISTORY,
    page=bench_report.HISTORY_PAGE,
    fetch=None,
    ask=input,
    sleep=time.sleep,
    out=print,
    today=None,
):
    today = today or datetime.date.today().isoformat()
    if limit is not None and limit < 1:
        # `--limit 0` would otherwise read as no limit: a full, paid run.
        raise SystemExit(f"--limit must be at least 1, not {limit}")
    configs = [c for c in configs if not isinstance(c, str) or c.strip()]
    if not configs:
        # A run with no model would compare nothing and still report success.
        raise SystemExit("no model to run: give --models provider:model[,provider:model...]")
    version, setup, entries = pack_side(pack, work)
    configs = [bench_providers.parse_config(c) if isinstance(c, str) else c for c in configs]
    # A model named twice would be asked, and paid for, twice.
    configs = list({c.slug: c for c in configs}.values())
    prices = _read_json(prices_path)["models"]
    for c in configs:
        if c.model not in prices:
            raise SystemExit(f"no price for {c.model} in {prices_path}")
    if not os.path.exists(hashes_path):
        raise SystemExit(f"no photo fingerprints at {hashes_path}: run benchmark.py fingerprint first")

    all_rows = testset.read_rows(csv_path)
    unscored = bench_photos.unscored_rows(all_rows, entries)
    if unscored:
        raise SystemExit(
            f"score.py has no result for {len(unscored)} underwater test photos (for example {unscored[:3]}), "
            "so which photos are held out cannot be told: rerun score.py on this test set"
        )
    rows = bench_photos.compared_rows(all_rows, entries)
    relabelled = sorted(r["id"] for r in rows if str(entries[r["id"]].get("gbif_key")) != r["gbif_key"])
    if relabelled:
        # The pack was scored against the old label: grading the cloud against
        # the new one would compare the two on different answers.
        raise SystemExit(
            f"{len(relabelled)} photos have a different label from when score.py ran (for example {relabelled[:3]}): rerun score.py first"
        )
    if limit:
        rows = bench_photos.trial_subset(rows, limit)
    photo_dir = os.path.join(work, "photos")
    hashes = bench_photos.read_hashes(hashes_path)
    rows, problems = bench_photos.check_photos(rows, photo_dir, hashes)
    for key, problem in sorted(problems.items()):
        out(f"left out {key}: {problem}")
    batch = not (direct or limit)
    # What each stored answer must have answered: the photo and its prompt.
    fingerprints = {bench_photos.photo_key(r): bench_providers.answer_fingerprint(hashes[bench_photos.photo_key(r)][0], r) for r in rows}

    providers = {c.slug: bench_providers.provider_for(c) for c in configs}
    errors = {c.slug: [] for c in configs}
    if not offline:
        todos = {}
        for c in configs:
            path = bench_answers.answers_path(c, root=root)
            pending_file = bench_answers.pending_path(c, root=root)
            pending = bench_answers.load_pending(pending_file)
            if pending["batches"]:
                out(f"{c.slug}: collecting {len(pending['batches'])} batches from an earlier run")
                _collect(providers[c.slug], c, path, pending_file, pending["batches"], pending["items"], sleep, c.slug, errors[c.slug], out)
            stored = bench_answers.load_answers(path)
            todos[c.slug] = [
                (r, fingerprints[bench_photos.photo_key(r)])
                for r in rows
                if (bench_photos.photo_key(r), fingerprints[bench_photos.photo_key(r)]) not in stored
                or bench_answers.needs_asking_again(stored[(bench_photos.photo_key(r), fingerprints[bench_photos.photo_key(r)])])
            ]

        total = 0.0
        for c in configs:
            stored = bench_answers.load_answers(bench_answers.answers_path(c, root=root))
            estimate = _estimate(stored, len(todos[c.slug]), prices[c.model], batch)
            total += estimate
            out(f"{c.slug}: {len(todos[c.slug])} photos to ask, about ${estimate:.2f}")
        out(f"total about ${total:.2f} ({'batches, half price' if batch else 'direct'})")
        if any(todos.values()):
            if max_usd is not None and total > max_usd:
                raise SystemExit(f"the estimate ${total:.2f} is over --max-usd {max_usd} (the estimate, not a cap on what is spent)")
            if not yes and ask("Go? [y/N] ").strip().lower() != "y":
                raise SystemExit("stopped before any paid call")
            for c in configs:
                todo = todos[c.slug]
                if not todo:
                    continue
                path = bench_answers.answers_path(c, root=root)
                if batch:
                    def items(todo=todo):
                        # Read one photo at a time, as each request is built.
                        for row, _ in todo:
                            with open(bench_photos.photo_path(photo_dir, row), "rb") as f:
                                yield (bench_photos.photo_key(row), row, f.read())

                    # The items are saved before anything is submitted and each
                    # batch id as soon as it exists, so a failure partway never
                    # loses a batch already paid for.
                    pending = {"batches": [], "items": {bench_photos.photo_key(r): [bench_photos.photo_key(r), sha] for r, sha in todo}}
                    pending_file = bench_answers.pending_path(c, root=root)
                    bench_answers.save_pending(pending_file, pending)

                    def submitted(batch_id, pending=pending, pending_file=pending_file):
                        pending["batches"].append(batch_id)
                        bench_answers.save_pending(pending_file, pending)

                    ids = providers[c.slug].submit_batches(c, items(), on_submitted=submitted)
                    out(f"{c.slug}: submitted {len(ids)} batches; an interrupted run collects them next time")
                    _collect(providers[c.slug], c, path, pending_file, ids, pending["items"], sleep, c.slug, errors[c.slug], out)
                else:
                    _ask_direct(providers[c.slug], c, todo, path, photo_dir, c.slug, errors[c.slug], out)

    grader = bench_grading.Grader(gbif_cache, fetch=fetch or bench_grading.default_fetch)
    results, by_config = [], {}
    try:
        for c in configs:
            stored = bench_answers.load_answers(bench_answers.answers_path(c, root=root))
            # A photo missing from a pending batch is asked again in this
            # same run; only one still without an answer was left unanswered.
            errors[c.slug] = [e for e in errors[c.slug] if e not in stored]
            photos = []
            for r in rows:
                key = bench_photos.photo_key(r)
                e = entries[r["id"]]
                photos.append(
                    bench_measures.Photo(
                        id=r["id"],
                        key=key,
                        group=r["group"],
                        region=r["region"],
                        created=r["created"],
                        page_url=r["page_url"],
                        label=r["label_name"],
                        in_pack=e["in_pack"],
                        side=e["side"],
                        pack=dict(e, genus_right=_pack_genus_right(e, r, grader)),
                        cloud=_cloud(stored.get((key, fingerprints[key])), r, grader),
                    )
                )
            by_config[c.slug] = photos
            price = prices[c.model]
            cuts = bench_measures.cutoffs(photos)
            results.append(
                {
                    "config": c.slug,
                    "figures": bench_measures.compare_both(photos, price, cuts),
                    "breakdowns": {
                        "group": bench_measures.breakdown(photos, lambda p: p.group, price, cuts),
                        "region": bench_measures.breakdown(photos, lambda p: p.region, price, cuts),
                        "box size": bench_measures.breakdown(photos, bench_measures.size_key, price, cuts),
                    },
                    "leakage": bench_measures.leakage(photos, price.get("training_cutoff"), price, cuts),
                    "lists": bench_measures.lists(photos),
                }
            )
    finally:
        grader.save()

    meta = {
        "date": today,
        "pack_version": version,
        "pack_setup": setup,
        "testset": bench_report.testset_fingerprint(csv_path),
        "photos_left_out": len(problems),
        "prompt_version": bench_providers.PROMPT_VERSION,
        "grading_version": bench_grading.GRADING_VERSION,
        "batch": batch,
        "limit": limit,
    }
    os.makedirs(root, exist_ok=True)
    report_path = os.path.join(root, "report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(bench_report.render_report(meta, results, bench_measures.everyone_wrong(by_config)))
    out(f"wrote {report_path}")
    for c in configs:
        if errors[c.slug]:
            out(f"{c.slug}: {len(errors[c.slug])} photos failed and were left unanswered")

    status = 0
    if not offline and any(res["figures"]["all"]["photos"] > res["figures"]["all"]["answered"] for res in results):
        # A run that left photos unanswered failed, trial or not.
        status = 1
    if not limit and not offline and not rows:
        # Every photo was left out: a record would compare nothing, yet read
        # as a complete run.
        out("no photo was compared, so this run was not added to the history")
        status = 1
    elif not limit and not offline:
        incomplete = [
            (c.slug, res["figures"]["all"]["photos"] - res["figures"]["all"]["answered"])
            for c, res in zip(configs, results)
            if res["figures"]["all"]["photos"] > res["figures"]["all"]["answered"]
        ]
        if incomplete:
            # A partial run would count every missing answer as wrong, and
            # adding only the complete models would add them again when the
            # rerun fills the gaps: the run is recorded whole or not at all.
            for slug, unanswered in incomplete:
                out(f"{slug}: {unanswered} photos have no answer")
            out("so this run was not added to the history, for any of its models; run again to ask them")
            status = 1
        else:
            for c, res in zip(configs, results):
                record_meta = {k: v for k, v in meta.items() if k != "limit"}
                record_meta.update({"config": c.slug, "prices": prices[c.model]})
                bench_report.append_history(bench_report.history_record(record_meta, res["figures"]), history)
            with open(page, "w", encoding="utf-8") as f:
                f.write(bench_report.render_history(bench_report.read_history(history)))
            out(f"added {len(configs)} records to {history}")
    return status


def fingerprint(work=DEFAULT_WORK, *, csv_path=CSV, hashes_path=bench_photos.PHOTO_HASHES, force=False, out=print):
    if os.path.exists(hashes_path) and not force:
        raise SystemExit(f"{hashes_path} exists; pass --force to fingerprint the photos again")
    n = bench_photos.write_hashes(testset.read_rows(csv_path), os.path.join(work, "photos"), hashes_path)
    out(f"fingerprinted {n} photos into {hashes_path}")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fingerprint", help="record every test photo's fingerprint")
    p.add_argument("--work", default=DEFAULT_WORK)
    p.add_argument("--force", action="store_true")
    for name, text in (("run", "ask the models, then report"), ("report", "report from stored answers only")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--pack", required=True)
        p.add_argument("--models", required=True, help="comma-separated provider:model[:key=value]")
        p.add_argument("--work", default=DEFAULT_WORK)
        p.add_argument("--limit", type=int)
        if name == "run":
            p.add_argument("--direct", action="store_true", help="ask directly instead of by batches")
            p.add_argument(
                "--max-usd",
                type=float,
                help="stop before any call when the estimated cost is over this; it checks the estimate, "
                "not actual spend, which can be higher (the first run guesses tokens per photo)",
            )
            p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = parser.parse_args(argv)
    if args.command == "fingerprint":
        fingerprint(args.work, force=args.force)
        return 0
    return run(
        os.path.abspath(args.pack),
        [m for m in args.models.split(",") if m.strip()],
        os.path.abspath(args.work),
        limit=args.limit,
        direct=getattr(args, "direct", False),
        max_usd=getattr(args, "max_usd", None),
        yes=getattr(args, "yes", False),
        offline=args.command == "report",
    )


if __name__ == "__main__":
    sys.exit(main())

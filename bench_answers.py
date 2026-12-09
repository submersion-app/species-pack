#!/usr/bin/env python3
"""The cloud model benchmark's stored answers, in the git-ignored build
folder: one file per model configuration and prompt version, keyed by
photo and the photo's fingerprint, so a rerun asks only what is new. Also
the batches a run submitted and has not collected yet, so an interrupted
run collects them instead of paying again.

Standard library only.
"""

import dataclasses
import datetime
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app_repo  # noqa: E402
import bench_providers  # noqa: E402

ROOT = os.path.join(app_repo.BUILD, "benchmark")


def _safe(slug):
    """The slug as a single file name: anything but letters, digits, dots,
    underscores and hyphens becomes `_`, so no part of it can be a path
    separator and the name stays inside the benchmark folder."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", slug)


def answers_path(config, root=ROOT):
    return os.path.join(root, "answers", _safe(config.slug), f"prompt-{bench_providers.PROMPT_VERSION}.jsonl")


def load_answers(path):
    """Stored answers by (photo key, answer fingerprint: the photo's bytes
    and its prompt, bench_providers.answer_fingerprint); a later line wins."""
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    out[(record["key"], record["sha256"])] = record
    return out


def needs_asking_again(record, max_tokens=None):
    """Whether a stored answer was cut off under a lower output limit than
    `max_tokens` (default the current one), so asking again with more room
    could finish it. One cut off at the current limit would be cut off again."""
    limit = bench_providers.MAX_TOKENS if max_tokens is None else max_tokens
    return record.get("status") == "truncated" and (record.get("tokens_out") or 0) < limit


def append_answer(path, key, sha, answer, batch):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    record = {"key": key, "sha256": sha, **dataclasses.asdict(answer), "batch": batch}
    record["at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def pending_path(config, root=ROOT):
    return os.path.join(root, "batches", f"{_safe(config.slug)}_prompt-{bench_providers.PROMPT_VERSION}.json")


def load_pending(path):
    """`{"batches": [ids], "items": {custom_id: [photo key, sha256]}}`,
    empty when nothing is pending."""
    if not os.path.exists(path):
        return {"batches": [], "items": {}}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_pending(path, pending):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(pending, f, indent=1)
    os.replace(path + ".part", path)


def clear_pending(path):
    if os.path.exists(path):
        os.remove(path)

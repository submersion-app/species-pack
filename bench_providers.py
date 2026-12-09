#!/usr/bin/env python3
"""The cloud model benchmark's providers: what a model is asked, how its
answer is read, and one class per provider. Claude is the first; another
provider is a class with the same methods, added to PROVIDERS.

A provider's SDK is imported only when that provider makes a call, so the
tests and every offline command run without it. Changing what a model is
asked (SYSTEM, prompt_text, ANSWER_SCHEMA) bumps PROMPT_VERSION, which
starts a new series in the history.
"""

import base64
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_photos  # noqa: E402

PROMPT_VERSION = 1
# Room for max effort: at 16,000, 5% to 7% of max-effort answers were cut off
# mid-thought and counted as wrong. An answer cut off under a lower limit is
# asked again (bench_answers.needs_asking_again).
MAX_TOKENS = 64000
# The Message Batches API takes at most 256 MB per batch; stay well under.
MAX_BATCH_BYTES = 200_000_000
DEFAULT_SETTINGS = {"claude": {"effort": "medium"}}
# The settings each provider sends. Any other key would change the slug but
# not the request, so two "different" configurations would ask the same.
KNOWN_SETTINGS = {"claude": {"effort"}}

SYSTEM = (
    "You identify marine life in underwater photos for a dive log app. "
    "Name the main animal (or coral, or plant) the photo is of. Give the "
    "scientific name at species level when you can. Your confidence is the "
    "probability, from 0 to 1, that your species is right. Be calibrated: a "
    "wrong answer given with high confidence is worse than a low-confidence one."
)

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "scientific_name": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["scientific_name", "confidence"],
    "additionalProperties": False,
}


def prompt_text(row):
    """The question asked about one photo: its region and rounded place,
    never anything that hints at the label."""
    region = row["region"].replace("-", " ")
    lat, lon = round(float(row["lat"])), round(float(row["lon"]))
    return f"Region: {region}, near latitude {lat}, longitude {lon}.\nWhat species is this?"


def answer_fingerprint(image_sha, row):
    """What a stored answer was an answer to: the photo's bytes and the
    question asked about it. A photo whose region or rounded place changes
    in the test set is asked again, even though its image did not change."""
    return hashlib.sha256(f"{image_sha}\n{prompt_text(row)}".encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model: str
    settings: tuple = ()

    @property
    def slug(self):
        return ":".join([self.provider, self.model] + [f"{k}={v}" for k, v in self.settings])


# A model name or setting goes into file names: no separators, and not only dots.
_NAME = re.compile(r"^(?!\.+$)[A-Za-z0-9._-]+$")


def parse_config(text):
    """`provider:model[:key=value...]`, with the provider's default
    settings filled in."""
    parts = text.strip().split(":")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(f"a model is provider:model[:key=value], not {text!r}")
    provider, model, *rest = parts
    if not _NAME.match(model):
        raise ValueError(f"a model name is letters, digits, dots, underscores and hyphens, not {model!r}")
    settings = dict(DEFAULT_SETTINGS.get(provider, {}))
    known = KNOWN_SETTINGS.get(provider)
    for part in rest:
        key, sep, value = part.partition("=")
        if not sep or not key:
            raise ValueError(f"a setting is key=value, not {part!r} in {text!r}")
        if not _NAME.match(key) or not _NAME.match(value):
            raise ValueError(f"a setting is letters, digits, dots, underscores and hyphens, not {part!r}")
        if known is not None and key not in known:
            raise ValueError(f"{provider} has no setting {key!r}; known: {', '.join(sorted(known))}")
        settings[key] = value
    return ModelConfig(provider, model, tuple(sorted(settings.items())))


@dataclass(frozen=True)
class Answer:
    status: str  # ok, refusal, truncated or invalid (confidence outside 0 to 1)
    name: str | None
    confidence: float | None
    tokens_in: int
    tokens_out: int
    note: str = ""


def chunk_by_size(items, size_of, limit=MAX_BATCH_BYTES):
    """`items` in order, split so each chunk's sizes sum to at most `limit`
    (an item larger than the limit goes alone)."""
    chunks, current, total = [], [], 0
    for item in items:
        size = size_of(item)
        if current and total + size > limit:
            chunks.append(current)
            current, total = [], 0
        current.append(item)
        total += size
    if current:
        chunks.append(current)
    return chunks


class ClaudeProvider:
    def __init__(self, client=None):
        self._given = client

    def _client(self):
        if self._given is None:
            import anthropic

            self._given = anthropic.Anthropic()
        return self._given

    def request_params(self, config, row, image):
        settings = dict(config.settings)
        return {
            "model": config.model,
            "max_tokens": MAX_TOKENS,
            "system": SYSTEM,
            "output_config": {
                "effort": settings.get("effort", "medium"),
                "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": bench_photos.media_type(image),
                                "data": base64.standard_b64encode(image).decode("ascii"),
                            },
                        },
                        {"type": "text", "text": prompt_text(row)},
                    ],
                }
            ],
        }

    def answer_from_message(self, message):
        u = message.usage
        tokens_in = (
            (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        )
        tokens_out = u.output_tokens or 0
        if message.stop_reason == "refusal":
            category = getattr(message.stop_details, "category", None) if message.stop_details else None
            return Answer("refusal", None, None, tokens_in, tokens_out, category or "")
        if message.stop_reason == "max_tokens":
            return Answer("truncated", None, None, tokens_in, tokens_out)
        text = next((b.text for b in message.content if b.type == "text"), "")
        data = json.loads(text)
        confidence = float(data["confidence"])
        # A confidence outside 0 to 1 (85 for 85%) cannot be compared with
        # the others: kept, so it is not asked again, but never named.
        status = "ok" if 0.0 <= confidence <= 1.0 else "invalid"
        return Answer(status, data["scientific_name"], confidence, tokens_in, tokens_out)

    def ask(self, config, row, image):
        # Streamed: the SDK refuses a non-streaming call with a limit this
        # large, since it could outlast the HTTP timeout. Batches need neither.
        with self._client().messages.stream(**self.request_params(config, row, image)) as stream:
            return self.answer_from_message(stream.get_final_message())

    def submit_batches(self, config, items, limit=MAX_BATCH_BYTES, on_submitted=None):
        """Submits `(custom_id, row, image)` items (any iterable, read once)
        as as many batches as the
        size limit needs; returns the batch ids in order. `on_submitted` is
        told each id as soon as its batch exists, so a failure creating a
        later batch never loses one already paid for."""
        ids = []

        def send(chunk):
            ids.append(self._client().messages.batches.create(requests=chunk).id)
            if on_submitted:
                on_submitted(ids[-1])

        # Requests are built as the items are read, and each batch is sent
        # as soon as it is full, so at most one batch is in memory at a time.
        chunk, total = [], 0
        for cid, row, image in items:
            request = {"custom_id": cid, "params": self.request_params(config, row, image)}
            size = len(json.dumps(request))
            if chunk and total + size > limit:
                send(chunk)
                chunk, total = [], 0
            chunk.append(request)
            total += size
        if chunk:
            send(chunk)
        return ids

    def batch_state(self, batch_id):
        return self._client().messages.batches.retrieve(batch_id).processing_status

    def batch_answers(self, batch_id):
        """Each request's Answer, or an exception for one that failed,
        expired or was cancelled (to be asked again)."""
        out = {}
        for result in self._client().messages.batches.results(batch_id):
            kind = result.result.type
            if kind == "succeeded":
                # Any answer that cannot be read is asked again, as a direct
                # one is: an exception here would leave the whole batch
                # uncollectable on every rerun.
                try:
                    out[result.custom_id] = self.answer_from_message(result.result.message)
                except Exception as e:  # noqa: BLE001
                    out[result.custom_id] = e
            else:
                # The error envelope's own type is always "error"; the kind
                # (invalid_request_error, api_error, ...) is inside it.
                error = getattr(result.result, "error", None)
                detail = getattr(getattr(error, "error", None), "type", None) or getattr(error, "type", "")
                out[result.custom_id] = RuntimeError(f"{kind}: {detail}".rstrip(": "))
        return out


PROVIDERS = {"claude": ClaudeProvider}


def provider_for(config, client=None):
    if config.provider not in PROVIDERS:
        raise ValueError(f"no provider called {config.provider}; known: {', '.join(sorted(PROVIDERS))}")
    return PROVIDERS[config.provider](client=client)

"""Portable, inference-only classifiers from the existing group chat experiment."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

from ._v3_features import OVERLAP_NAMES, REPAIRED_NAMES, _document, _message_ngrams, _overlap, _repaired
from .core import GateDecision, Message, Participant


FORMAT = "group_chat_sim.frozen_linear.v1"
STRUCTURAL_NAMES = (*REPAIRED_NAMES, *OVERLAP_NAMES)
HISTORY_LIMIT = 6


def _finite(value):
    if type(value) not in {int, float}:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _unique_keys(pairs):
    document = {}
    for key, value in pairs:
        if key in document:
            raise ValueError(f"Duplicate key in frozen model: {key}")
        document[key] = value
    return document


class FrozenGate:
    def __init__(self, payload: dict, experiment: Participant, path: Path, digest: str):
        if type(payload) is not dict or payload.get("format") != FORMAT:
            raise ValueError("Unsupported frozen model format")
        self._algorithm = payload.get("algorithm")
        dimensions = 2 if self._algorithm == "bernoulli_nb" else 1
        if self._algorithm not in ("bernoulli_nb", "linear_svm"):
            raise ValueError("Unsupported frozen model algorithm")
        self._nickname = payload.get("nickname")
        if not isinstance(self._nickname, str) or not self._nickname or experiment.name != self._nickname:
            raise ValueError("Experiment robot name must match the frozen model nickname")
        self._experiment_id = experiment.id
        self._threshold = payload.get("threshold")
        if not _finite(self._threshold):
            raise ValueError("Frozen model requires a finite original threshold")
        biases = payload.get("biases")
        if type(biases) is not list or len(biases) != dimensions or not all(map(_finite, biases)):
            raise ValueError("Invalid frozen model biases")
        features = payload.get("features")
        if type(features) is not dict or not features:
            raise ValueError("Missing frozen model feature coefficients")
        # The source sparse matrices accumulate active columns in their training order.
        names = list(features)
        structure = STRUCTURAL_NAMES if self._algorithm == "linear_svm" else ()
        if tuple(names[:len(structure)]) != structure or any(
            not name.startswith("char:") or not 2 <= len(name[5:]) <= 4 for name in names[len(structure):]
        ):
            raise ValueError("Frozen model feature names do not match the trained encoding")
        if any(type(weights) is not list or len(weights) != dimensions or not all(map(_finite, weights))
               for weights in features.values()):
            raise ValueError("Invalid frozen model feature coefficients")
        self._biases = tuple(biases)
        self._weights = tuple(tuple(weights) for weights in features.values())
        self._vocabulary = {name[5:]: i for i, name in enumerate(names) if name.startswith("char:")}
        provenance = payload.get("provenance")
        trial = payload.get("trial")
        if not isinstance(trial, str) or not trial.strip() or type(provenance) is not dict or any(
            not isinstance(provenance.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", provenance[key])
            for key in ("source_model_sha256", "source_selection_sha256")
        ):
            raise ValueError("Missing source model provenance")
        self._metadata = {
            "trial": trial,
            "algorithm": self._algorithm,
            "score_kind": "log_odds" if self._algorithm == "bernoulli_nb" else "margin",
            "threshold": self._threshold,
            "nickname": self._nickname,
            "history_limit": HISTORY_LIMIT,
            "scope": "nickname_without_at",
            "model_path": str(path.resolve()),
            "model_sha256": digest,
            "provenance": {key: provenance[key] for key in ("source_model_sha256", "source_selection_sha256")},
        }

    @property
    def metadata(self) -> dict:
        return deepcopy(self._metadata)

    def decide(self, history: tuple[Message, ...]) -> GateDecision:
        if not history or history[-1].speaker_id == self._experiment_id:
            raise ValueError("Expected a member as the most recent speaker")
        if self._nickname not in history[-1].text:
            return GateDecision(None, None, "outside_nickname_scope")

        def record(message):
            role = "bot" if message.speaker_id == self._experiment_id else "member"
            return {"speaker_id": message.speaker_id, "role": role, "text": message.text}

        sample = {"context": [record(m) for m in history[-HISTORY_LIMIT - 1:-1]],
                  "batch": [record(history[-1])]}
        grams = set(_message_ngrams(_document(sample)))
        active = {self._vocabulary[gram] for gram in grams if gram in self._vocabulary}
        if self._algorithm == "linear_svm":
            cues = _repaired(sample, self._nickname) + _overlap(sample, self._nickname)
            active.update(i for i, present in enumerate(cues) if present)
        totals = [0.0] * len(self._biases)
        for index in sorted(active):
            for column, weight in enumerate(self._weights[index]):
                totals[column] += weight
        raw = [value + bias for value, bias in zip(totals, self._biases, strict=True)]
        if self._algorithm == "linear_svm":
            score = raw[0]
        else:
            negative, positive = raw
            top = max(negative, positive)
            normalizer = top + math.log1p(math.exp(min(negative, positive) - top))
            score = (positive - normalizer) - (negative - normalizer)
        if not math.isfinite(score):
            raise ValueError("Nonfinite frozen model score")
        should_reply = score >= self._threshold
        reason = "score_at_or_above_threshold" if should_reply else "score_below_threshold"
        return GateDecision(score, should_reply, reason)


def load_frozen_gate(model_path: Path, experiment: Participant) -> FrozenGate:
    """Load coefficients and feature names as data, with no pickle dependency."""
    path = Path(model_path)
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
    return FrozenGate(payload, experiment, path, hashlib.sha256(raw).hexdigest())

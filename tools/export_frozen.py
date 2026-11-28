"""One-time export from the trusted ChatBot-Wechat experiment to portable JSON.

Run with the source experiment's Python environment. Normal simulator use does
not require that environment or the original project.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
TRIALS = ("B0", "SVM_text")
ROBOT_NAME = "小舟"
ROBOT_ID = "bot"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write(path, payload):
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if path.exists() and path.read_bytes() != raw:
        raise FileExistsError(f"Refusing to overwrite a different export: {path}")
    path.write_bytes(raw)


def portable_payload(trial, original, format_name):
    import numpy as np

    pipe = original._pipeline
    classifier = pipe["classifier"]
    names = [str(value) for value in pipe["features"].get_feature_names_out()]
    if list(classifier.classes_) != [0, 1]:
        raise ValueError("Unexpected original class order")
    if trial == "B0":
        if classifier.binarize is not None or not pipe["features"].binary:
            raise ValueError("Expected original binary Bernoulli features")
        absent = np.log(1 - np.exp(classifier.feature_log_prob_))
        weights = (classifier.feature_log_prob_ - absent).T
        biases = classifier.class_log_prior_ + absent.sum(axis=1)
        algorithm = "bernoulli_nb"
    elif trial == "SVM_text":
        if pipe["features"].group != "text" or not pipe["features"].vectorizer_.binary:
            raise ValueError("Expected original binary text + structural features")
        weights = classifier.coef_.T
        biases = classifier.intercept_
        algorithm = "linear_svm"
    else:
        raise ValueError(f"Unsupported export {trial}")
    if len(names) != len(weights):
        raise ValueError("Frozen estimator and vocabulary dimensions do not agree")
    return {
        "format": format_name, "trial": trial, "algorithm": algorithm, "nickname": original.metadata["nickname"],
        "threshold": original.metadata["threshold"], "biases": biases.tolist(),
        "features": dict(zip(names, weights.tolist(), strict=True)),
        "provenance": {"source_model_sha256": original.metadata["model_sha256"],
                       "source_selection_sha256": original.metadata["evidence_sha256"]},
    }


def samples(data, simulation, read_message):
    for split in ("validation", "test"):
        path = data / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if len(row["batch"]) != 1:
                raise ValueError("Source fixture expects one current member message")
            source_messages = row["context"] + row["batch"]
            messages = [read_message(ROBOT_ID if msg["role"] == "bot" else "member:" + msg["speaker_id"], msg["text"])
                        for msg in source_messages]
            yield split, tuple(messages)
    if simulation:
        for path in sorted(simulation.glob("s*-*/events.jsonl")):
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if rows[-1]["type"] != "summary":
                raise ValueError(f"Simulation record is incomplete: {path.name}")
            recorded_robot = rows[0]["experiment"]["id"]
            history = []
            for event in rows:
                if event["type"] in {"member_message", "experiment_message"}:
                    speaker_id = ROBOT_ID if event["speaker_id"] == recorded_robot else "member:" + event["speaker_id"]
                    history.append(read_message(speaker_id, event["text"]))
                if event["type"] == "member_message":
                    yield "simulation", tuple(history)


def verify(trial, original, installed, windows):
    counts = {}
    maximum_error = 0.0
    fixtures = []
    for label, window in windows:
        result = installed.decide(window)
        recorded = original.decide(window)
        if (result.should_reply, result.reason) != (recorded.should_reply, recorded.reason):
            raise ValueError(f"{trial} action differs in {label}: {result} versus {recorded}")
        counts[label] = counts.get(label, 0) + 1
        if recorded.score is None:
            if result.score is not None:
                raise ValueError("Unexpected score from a skipped sample")
        else:
            if not math.isclose(result.score, recorded.score, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"{trial} score differs in {label}: {result.score} versus {recorded.score}")
            maximum_error = max(maximum_error, abs(result.score - recorded.score))
        if label == "test" and len(fixtures) < 4 and recorded.should_reply not in {f["should_reply"] for f in fixtures}:
            fixtures.append({"model": trial, "history": [{"speaker_id": message.speaker_id, "text": message.text}
                                                         for message in window],
                             "score": recorded.score, "should_reply": recorded.should_reply,
                             "reason": recorded.reason})
    return {"windows_checked": counts, "max_absolute_score_difference": maximum_error}, fixtures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Path to the trusted ChatBot-Wechat project")
    parser.add_argument("--check-simulations", type=Path, help="Optional directory of complete source simulation logs")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    sys.path[:0] = [str(ROOT / "src"), str(source), str(source / "src")]
    from experiments.group_chat_sim.gates import FrozenV3Gate
    from group_chat_sim.core import Message, Participant
    from group_chat_sim.frozen import FORMAT, FrozenGate

    experiment = Participant(ROBOT_ID, ROBOT_NAME, "Frozen experiment export")
    selection = source / "experiments/naive_bayes_reply/v3/results/20261127-01/frozen_selection.json"
    data = source / "experiments/naive_bayes_reply/v3/data"
    base = source / "artifacts/nb_reply/20261127-v3"
    windows = list(samples(data, args.check_simulations, Message))
    payloads, checks, fixtures = {}, {}, []
    for trial in TRIALS:
        original = FrozenV3Gate(base / f"{trial}.joblib", selection, ROBOT_ID, ROBOT_NAME)
        payload = portable_payload(trial, original, FORMAT)
        candidate = FrozenGate(payload, experiment, ROOT / "models" / f"{trial}.json", "pending")
        check, new_fixtures = verify(trial, original, candidate, windows)
        fixtures.extend(new_fixtures)
        payloads[trial] = payload
        checks[trial] = check
    for trial, payload in payloads.items():
        path = ROOT / "models" / f"{trial}.json"
        write(path, payload)
        checks[trial]["exported_sha256"] = sha256(path.read_bytes())
    write(ROOT / "tests" / "frozen_examples.json", fixtures)
    write(ROOT / "models" / "verification.json", checks)
    print(json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()

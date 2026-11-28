from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from group_chat_sim.core import GateDecision, Message, Participant
from group_chat_sim.frozen import load_frozen_gate


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BOT = Participant("bot", "小舟", "群聊机器人")
EXAMPLES = json.loads((Path(__file__).with_name("frozen_examples.json")).read_text(encoding="utf-8"))


@pytest.mark.parametrize("example", EXAMPLES, ids=[f"{e['model']}-{e['should_reply']}" for e in EXAMPLES])
def test_migrated_frozen_score_and_decision_match_source_examples(example):
    gate = load_frozen_gate(MODELS / f"{example['model']}.json", BOT)
    result = gate.decide(tuple(Message(**item) for item in example["history"]))
    assert result.score == pytest.approx(example["score"], abs=1e-12)
    assert result.should_reply is example["should_reply"]
    assert result.reason == example["reason"]


@pytest.mark.parametrize("name", ("B0", "SVM_text"))
def test_frozen_scope_and_model_file_provenance(name):
    file = MODELS / f"{name}.json"
    gate = load_frozen_gate(file, BOT)
    verification = json.loads((MODELS / "verification.json").read_text(encoding="utf-8"))[name]
    assert gate.metadata["model_sha256"] == hashlib.sha256(file.read_bytes()).hexdigest() == verification["exported_sha256"]
    assert gate.metadata["threshold"] == json.loads(file.read_text(encoding="utf-8"))["threshold"]
    assert gate.metadata["scope"] == "nickname_without_at"
    assert gate.decide((Message("bot", "大家想做什么？"), Message("member", "只是聊天"))) == GateDecision(
        None, None, "outside_nickname_scope"
    )
    with pytest.raises(ValueError, match="nickname"):
        load_frozen_gate(file, Participant("bot", "另一个名字", "机器人"))


def test_pure_text_gate_is_binary_uses_original_threshold_and_accepts_its_boundary(tmp_path):
    path = MODELS / "B0.json"
    original = json.loads(path.read_text(encoding="utf-8"))
    original["biases"] = [0, 0]
    original["features"] = {"char:小舟": [0, 2]}
    original["threshold"] = 2
    artifact = tmp_path / "test_binary.json"
    artifact.write_text(json.dumps(original, ensure_ascii=False), encoding="utf-8")
    gate = load_frozen_gate(artifact, BOT)
    single = gate.decide((Message("member", "小舟"),))
    repeated = gate.decide((Message("a", "小舟"), Message("bot", "好啊"), Message("member", "小舟 小舟")))
    assert single == repeated == GateDecision(2.0, True, "score_at_or_above_threshold")


def test_svm_ignores_history_older_than_the_training_window():
    gate = load_frozen_gate(MODELS / "SVM_text.json", BOT)
    recent = tuple(Message("member", f"刚才第 {number} 次确认活动安排。") for number in range(6))
    current = Message("member", "小舟，这个活动方案安排得怎么样？")
    assert gate.decide((*recent, current)) == gate.decide((Message("bot", "此前已答复问题。"), *recent, current))


@pytest.mark.parametrize("invalid", ({"format": "other"}, {"threshold": "0"}, {"threshold": True},
                                     {"biases": [0]}, {"features": {"unknown": [0, 0]}}))
def test_frozen_file_fails_early_on_invalid_model_schema(tmp_path, invalid):
    original = json.loads((MODELS / "B0.json").read_text(encoding="utf-8"))
    file = tmp_path / "invalid.json"
    file.write_text(json.dumps(original | invalid, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        load_frozen_gate(file, BOT)

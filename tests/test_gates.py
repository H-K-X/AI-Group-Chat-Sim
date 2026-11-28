import hashlib
from pathlib import Path

import pytest

from group_chat_sim.core import GateDecision, Message, Participant, TurnError
from group_chat_sim.gates import load_gate


BOT = Participant("bot", "小舟", "群聊机器人")


def message(text):
    return Message("lin", text)


def test_keyword_gate_applies_optional_scope_and_uses_latest_message():
    gate = load_gate("keyword", experiment=BOT, nickname_only=True, options={"keywords": ["查天气"]})
    assert gate.decide((message("小舟，查天气"),)).should_reply is True
    assert gate.decide((message("小舟，查天气"), message("小舟刚发过了"))).should_reply is False
    assert gate.decide((message("查天气"),)) == GateDecision(None, None, "outside_nickname_scope")
    assert gate.metadata == {"kind": "keyword", "threshold": 0.5, "scope": "nickname_only"}


@pytest.mark.parametrize("history", [(), (Message(BOT.id, "我的正文"),)])
def test_gate_requires_an_incoming_participant_message(history):
    with pytest.raises(TurnError, match="普通成员"):
        load_gate("keyword", experiment=BOT).decide(history)


def test_local_code_requires_opt_in_before_import(tmp_path):
    path = tmp_path / "bad.py"
    marker = tmp_path / "imported.txt"
    path.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n", encoding="utf-8")
    with pytest.raises(ValueError, match="--allow-local-code"):
        load_gate("python", experiment=BOT, entrypoint=f"{path}:factory")
    with pytest.raises(ValueError, match="--allow-local-code"):
        load_gate("joblib", experiment=BOT, model_path=tmp_path / "untrusted.joblib")
    assert not marker.exists()


def test_file_plugin_receives_full_history_and_model_without_persisting_options(tmp_path):
    path = tmp_path / "contextual.py"
    artifact = tmp_path / "chosen.txt"
    artifact.write_text("fixture model contents", encoding="utf-8")
    path.write_text('''from group_chat_sim.core import GateDecision


def factory(*, model_path, threshold, experiment, options):
    assert model_path.read_text(encoding="utf-8") == "fixture model contents"
    assert experiment.name == "小舟"
    assert options["private_option"] == "do not include me in logs"

    class Gate:
        def decide(self, history):
            score = float(history[-2].speaker_id != experiment.id and history[-2].text == "需要帮忙")
            return GateDecision(score, score >= threshold, "fixture")

    return Gate()
''', encoding="utf-8")
    gate = load_gate("python", experiment=BOT, model_path=artifact, entrypoint=f"{path}:factory", threshold=0.7,
                     options={"private_option": "do not include me in logs"}, allow_local_code=True)
    assert gate.decide((message("需要帮忙"), message("你呢？"))).should_reply is True
    assert gate.decide((Message(BOT.id, "需要帮忙"), message("你呢？"))).should_reply is False
    assert gate.metadata["model_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert gate.metadata["plugin_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "private_option" not in repr(gate.metadata) and "include me" not in repr(gate.metadata)


def test_importable_plugin_and_sanitized_runtime_failure(tmp_path, monkeypatch):
    path = tmp_path / "sample_gate.py"
    path.write_text('''class Gate:
    def decide(self, history):
        raise ValueError("private message contents")

def factory(**kwargs):
    return Gate()
''', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    gate = load_gate("python", experiment=BOT, entrypoint="sample_gate:factory", allow_local_code=True)
    with pytest.raises(TurnError) as error:
        gate.decide((message("测试"),))
    assert error.value.code == "python_gate_failed"
    assert "private" not in str(error.value)


def test_joblib_gate_requires_finite_threshold(tmp_path):
    for cutoff in (None, True, float("inf"), float("nan"), 2.0):
        with pytest.raises(ValueError, match="threshold"):
            load_gate("joblib", experiment=BOT, model_path=tmp_path / "missing.joblib",
                      allow_local_code=True, threshold=cutoff)


@pytest.mark.parametrize("mode", ["probability", "margin"])
def test_loads_trained_sklearn_text_pipeline(tmp_path, mode):
    pytest.importorskip("sklearn")
    import joblib
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC

    classifier = MultinomialNB() if mode == "probability" else LinearSVC(random_state=23)
    pipeline = make_pipeline(CountVectorizer(), classifier).fit(
        ["reply please", "reply answer", "silent talk", "silent chat"], [1, 1, 0, 0],
    )
    model = tmp_path / "trained.joblib"
    joblib.dump(pipeline, model)
    gate = load_gate("joblib", experiment=BOT, model_path=model, threshold=0.5 if mode == "probability" else 0.0,
                     allow_local_code=True, options={"score": mode})
    positive = gate.decide((message("silent talk"), message("reply answer")))
    negative = gate.decide((message("reply please"), message("silent chat")))
    assert positive.should_reply is True and negative.should_reply is False
    assert gate.metadata["model_path"] == str(model.resolve())
    assert gate.metadata["score_kind"] == mode

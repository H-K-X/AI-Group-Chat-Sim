import json
from pathlib import Path

import httpx
import pytest

from group_chat_sim import config
from group_chat_sim.cli import gate_for, main, make_roles, run_logged
from group_chat_sim.config import Provider, load_settings, provider_key
from group_chat_sim.core import TurnError
from group_chat_sim.records import read_record


ROOT = Path(__file__).resolve().parents[1]


def config_file(tmp_path, gate='kind = "keyword"'):
    text = (ROOT / "experiment.example.toml").read_text(encoding="utf-8")
    text = text.split("[gate]")[0].replace("rounds = 20", "rounds = 2")
    path = tmp_path / "experiment.toml"
    path.write_text(text + "[gate]\n" + gate + "\n", encoding="utf-8")
    return path


def test_provider_source_precedence(monkeypatch):
    provider = Provider(endpoint="https://service.example/chat/completions", model="test", api_key_env="SIM_KEY_TEST")
    monkeypatch.delenv("SIM_KEY_TEST", raising=False)
    monkeypatch.setattr(config, "_windows_user_variable", lambda name: "saved-key")
    assert provider_key(provider) == "saved-key"
    monkeypatch.setenv("SIM_KEY_TEST", "process-key")
    assert provider_key(provider) == "process-key"
    monkeypatch.setenv("SIM_KEY_TEST", "not valid")
    with pytest.raises(ValueError, match="SIM_KEY_TEST") as error:
        provider_key(provider)
    assert "not valid" not in str(error.value)


def test_config_validates_rounds_people_and_full_api_path(tmp_path):
    input_file = config_file(tmp_path)
    settings = load_settings(input_file)
    assert settings.rounds == 2 and len(settings.participants) == 3
    text = input_file.read_text(encoding="utf-8").replace("api.deepseek.com/chat/completions", "api.deepseek.com")
    input_file.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="full Chat Completions path"):
        load_settings(input_file)
    values = settings.model_dump()
    values["participants"].append({"id": "new", "name": "新成员", "persona": "新设定", "provider": "main"})
    values["rounds"] = 70
    varied = config.Settings.model_validate(values)
    assert len(varied.participants) == 4 and varied.rounds == 70


def test_demo_and_replay_run_completely_offline(tmp_path, monkeypatch):
    # Attempting to resolve a key during offline commands is a regression.
    monkeypatch.setattr("group_chat_sim.cli.provider_key", lambda provider: pytest.fail("unexpected API key read"))
    output = tmp_path / "demo-run"
    assert main(["demo", "--output", str(output)]) == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert [summary[k] for k in ("tp", "fp", "fn", "tn")] == [2, 0, 0, 2]
    transcript = (output / "transcript.md").read_text(encoding="utf-8")
    assert "作者标注接话，模型接话" in transcript
    assert "作者标注沉默，模型沉默" in transcript
    input_file = config_file(tmp_path, 'kind = "keyword"\n[gate.options]\nkeywords = ["周六"]')
    replay_file = tmp_path / "replays" / "different-keyword.json"
    arguments = ["replay", "--config", str(input_file), "--events", str(output / "events.jsonl"), "--output", str(replay_file)]
    assert main(arguments) == 0
    result = json.loads(replay_file.read_text(encoding="utf-8"))
    assert [result["summary"][k] for k in ("tp", "fp", "fn", "tn")] == [0, 1, 2, 1]
    assert len(result["source_events_sha256"]) == 64
    assert main(arguments) == 2


def test_plugin_path_is_relative_to_config_and_needs_explicit_trust(tmp_path, monkeypatch, capsys):
    project = tmp_path / "experiment-dir"
    project.mkdir()
    input_file = config_file(project, 'kind = "python"\nentrypoint = "local.py:factory"')
    plugin = project / "local.py"
    plugin.write_text('from group_chat_sim import GateDecision\n'
                      'class Gate:\n'
                      '    def decide(self, history):\n'
                      '        return GateDecision(0.0, False, "fixture")\n'
                      'def factory(**settings):\n'
                      '    return Gate()\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROUP_SIM_API_KEY", "should-not-appear")
    arguments = ["check", "--config", str(input_file)]
    assert main(arguments) == 2
    assert main([*arguments, "--allow-local-code"]) == 0
    captured = capsys.readouterr()
    assert "should-not-appear" not in (captured.out + captured.err)


async def test_real_role_configuration_and_classifier_drive_transcript(tmp_path):
    src = config_file(tmp_path)
    base = load_settings(src).model_dump()
    base["planner"]["model"] = "planner-model"
    base["experiment"]["model"] = "reply-model"
    base["participants"][0]["model"] = "first-member"
    base["participants"][1]["provider"] = "second"
    base["providers"]["second"] = {
        "endpoint": "https://different.example/chat/completions", "model": "second-member", "api_key_env": "SECOND_KEY",
    }
    settings = config.Settings.model_validate(base)
    expected_models = ["planner-model", "first-member", "reply-model", "planner-model", "second-member"]
    responses = [{"speaker_id": "lin"}, {"text": "小舟，几点集合？", "reply_expected": True},
                 {"text": "三点集合吧。"}, {"speaker_id": "he"},
                 {"text": "我带两副卡牌。", "reply_expected": False}]
    seen = []

    def respond(request):
        payload = json.loads(request.content)
        index = len(seen)
        assert payload["model"] == expected_models[index]
        assert request.headers["Authorization"] == ("Bearer second-fake-key" if index == 4 else "Bearer first-fake-key")
        data = json.loads(payload["messages"][-1]["content"])
        assert "reply_expected" not in payload["messages"][-1]["content"]
        if index == 2:
            assert data["history"][-1]["text"] == "小舟，几点集合？"
        if index == 3:
            assert data["history"][-1]["text"] == "三点集合吧。"
        seen.append(payload["model"])
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": json.dumps(responses[index], ensure_ascii=False)}}]})

    gate = gate_for(settings, src)
    output = tmp_path / "real-test"
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        llm, models = make_roles(settings, client, {"main": "first-fake-key", "second": "second-fake-key"})
        stats = await run_logged(settings, llm, gate, mode="llm", models=models, output=output)
    assert stats["tp"] == stats["tn"] == 1 and stats["experiment_messages"] == 1
    assert seen == expected_models
    raw = (output / "events.jsonl").read_text(encoding="utf-8")
    assert "fake-key" not in raw
    assert read_record(output / "events.jsonl")[0][-1]["type"] == "summary"


async def test_interrupted_provider_run_leaves_inspectable_events(tmp_path):
    path = config_file(tmp_path)
    settings = load_settings(path)

    class FailingPlanner:
        async def plan(self, *args):
            raise TurnError("测试中断", code="fixture_interruption")

    output = tmp_path / "partial"
    with pytest.raises(TurnError, match="测试中断"):
        await run_logged(settings, FailingPlanner(), gate_for(settings, path), mode="llm", models={}, output=output)
    assert "fixture_interruption" in (output / "events.jsonl").read_text(encoding="utf-8")
    assert (output / "transcript.md").is_file()
    assert not (output / "summary.json").exists()
    with pytest.raises(ValueError, match="完整 events.jsonl"):
        read_record(output / "events.jsonl")

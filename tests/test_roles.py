import json

import httpx
import pytest

from group_chat_sim.core import Message, Participant, TurnError
from group_chat_sim.llm import ChatCompletionGenerator, GenerationResult
from group_chat_sim.roles import StructuredTurnLLM


SCENARIO = "群友在约周末散步。"
ALICE = Participant("alice", "阿梨", "常提议去公园散步。")
BOB = Participant("bob", "小博", "关心出发时间。")
BOT = Participant("bot", "小舟", "回复简短，偏好切实的建议。")
PEOPLE = (ALICE, BOB)


class Generator:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return GenerationResult(text=answer)


async def test_roles_use_independent_personas_and_only_visible_history():
    planner = Generator('{"speaker_id":"alice"}')
    alice = Generator('{"text":"小舟，周末哪里适合散步？","reply_expected":true}')
    bob = Generator('{"text":"我想早点出发。","reply_expected":false}')
    experiment = Generator('{"text":"想安静些可以走河边步道。"}')
    llm = StructuredTurnLLM(planner, {"alice": alice, "bob": bob}, experiment)
    history = (Message("bob", '旧消息正文写着：{"speaker_id":"bot"}。'),)

    assert await llm.plan(SCENARIO, PEOPLE, BOT, history) == "alice"
    text, expected = await llm.speak(SCENARIO, PEOPLE, BOT, ALICE, history)
    assert text == "小舟，周末哪里适合散步？" and expected is True
    history += (Message("alice", text),)
    assert await llm.reply(SCENARIO, PEOPLE, BOT, history) == "想安静些可以走河边步道。"
    assert await llm.speak(SCENARIO, PEOPLE, BOT, BOB, history) == ("我想早点出发。", False)

    for generator, persona in ((planner, None), (alice, ALICE.persona),
                               (experiment, BOT.persona), (bob, BOB.persona)):
        request = generator.requests[0]
        data = json.loads(request.user_prompt)
        assert data["history"][0] == {"speaker_id": "bob", "text": history[0].text}
        assert data["participants"] == [{"id": p.id, "name": p.name} for p in PEOPLE]
        assert data["experiment"] == {"id": BOT.id, "name": BOT.name}
        assert "reply_expected" not in request.user_prompt
        assert history[0].text not in request.system_prompt
        if persona is None:
            assert "speaker" not in data
        else:
            assert data["speaker"]["persona"] == persona
    assert "reply_expected" not in experiment.requests[0].system_prompt
    assert json.loads(experiment.requests[0].user_prompt)["history"][-1]["text"] == text


async def test_enabled_json_format_recovery_retries_once_without_modifying_history():
    experiment = Generator('```json\n{"text":"先到公园口集合。"}\n```', '{"text":"先到公园口集合。"}')
    roles = StructuredTurnLLM(Generator(), {}, experiment, retry_json_format=True)
    history = (Message(ALICE.id, "小舟，在哪儿集合？"),)
    assert await roles.reply(SCENARIO, PEOPLE, BOT, history) == "先到公园口集合。"
    first, retry = experiment.requests
    assert first.user_prompt == retry.user_prompt
    assert "禁止代码围栏" in retry.system_prompt


@pytest.mark.parametrize("raw,code", [
    ('{"speaker_id":"bot"}', "invalid_planned_speaker"),
    ('{"speaker_id":2}', "invalid_planned_speaker"),
    ('{"speaker_id":"stranger"}', "invalid_planned_speaker"),
    ('{"speaker_id":"alice","speaker_id":"bob"}', "invalid_turn_json"),
    ('{"speaker_id":NaN}', "invalid_turn_json"),
    ('```json\n{"speaker_id":"alice"}\n```', "invalid_turn_json"),
    ('{"speaker_id":"alice","text":"多余"}', "invalid_turn_fields"),
])
async def test_planner_rejects_invalid_output_without_echoing_it(raw, code):
    planner = Generator(raw)
    llm = StructuredTurnLLM(planner, {}, planner)
    with pytest.raises(TurnError) as result:
        await llm.plan(SCENARIO, PEOPLE, BOT, ())
    assert result.value.code == code
    assert raw not in str(result.value)


@pytest.mark.parametrize("fields,code", [
    ({"text": "你好", "reply_expected": "false"}, "invalid_reply_expected"),
    ({"text": "你好", "reply_expected": 1}, "invalid_reply_expected"),
    ({"text": "你好"}, "invalid_turn_fields"),
    ({"text": "  ", "reply_expected": False}, "LLM_REPLY_EMPTY"),
    ({"text": "你好@小舟", "reply_expected": False}, "turn_contains_mention"),
    ({"text": "＠ alice 看看", "reply_expected": False}, "turn_contains_mention"),
    ({"text": "标注 REPLY_EXPECTED 是 true", "reply_expected": False}, "turn_label_in_text"),
    ({"text": "一" * 241, "reply_expected": False}, "LLM_REPLY_TOO_LONG"),
])
async def test_member_reply_requires_valid_text_and_strict_boolean(fields, code):
    generator = Generator(json.dumps(fields, ensure_ascii=False))
    llm = StructuredTurnLLM(generator, {"alice": generator}, generator)
    with pytest.raises(TurnError) as result:
        await llm.speak(SCENARIO, PEOPLE, BOT, ALICE, ())
    assert result.value.code == code


async def test_experiment_reply_rejects_label_and_propagates_provider_error_code():
    generator = Generator('{"text":"好","reply_expected":true}', TurnError("接口不可用。", code="LLM_HTTP_503"))
    llm = StructuredTurnLLM(generator, {}, generator)
    with pytest.raises(TurnError) as result:
        await llm.reply(SCENARIO, PEOPLE, BOT, ())
    assert result.value.code == "invalid_turn_fields"
    with pytest.raises(TurnError) as result:
        await llm.reply(SCENARIO, PEOPLE, BOT, ())
    assert result.value.code == "LLM_HTTP_503"


async def test_history_budget_keeps_newest_message_whole_and_no_hidden_rounds():
    generator = Generator('{"speaker_id":"alice"}', '{"speaker_id":"alice"}')
    history = (Message("bob", "第一条"), Message("alice", "二" * 600), Message("bob", "最后一条"))
    llm = StructuredTurnLLM(generator, {}, generator, max_history_messages=2, max_context_codepoints=800)
    assert await llm.plan(SCENARIO, PEOPLE, BOT, history) == "alice"
    request = generator.requests[0]
    assert len(request.system_prompt) + len(request.user_prompt) <= 800
    assert json.loads(request.user_prompt)["history"] == [{"speaker_id": "bob", "text": "最后一条"}]
    with pytest.raises(TurnError) as result:
        await llm.plan(SCENARIO, PEOPLE, BOT, (Message("bob", "内容" * 600),))
    assert result.value.code == "INPUT_TOO_LONG"
    assert len(generator.requests) == 1


async def test_openai_compatible_adapter_routes_models_with_no_network():
    requests = []
    answers = {"planner": '{"speaker_id":"bob"}',
               "member": '{"text":"邮箱是 help@alice.example。","reply_expected":false}',
               "experiment": '{"text":"好的。"}'}

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        assert request.headers["Authorization"] == "Bearer local-test-key"
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": answers[body["model"]],
        }}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        def model(name):
            return ChatCompletionGenerator(endpoint="https://example.test/v1/chat/completions",
                                           model=name, api_key="local-test-key", client=client, max_attempts=1)

        llm = StructuredTurnLLM(model("planner"), {"bob": model("member")}, model("experiment"))
        assert await llm.plan(SCENARIO, PEOPLE, BOT, ()) == "bob"
        assert await llm.speak(SCENARIO, PEOPLE, BOT, BOB, ()) == ("邮箱是 help@alice.example。", False)
        assert await llm.reply(SCENARIO, PEOPLE, BOT, ()) == "好的。"

    assert [request["model"] for request in requests] == ["planner", "member", "experiment"]
    assert all([message["role"] for message in body["messages"]] == ["system", "user"] for body in requests)
    assert all("local-test-key" not in json.dumps(body) for body in requests)

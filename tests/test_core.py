"""Test the simulation loop with deterministic speakers and classifier decisions."""

from dataclasses import fields

import pytest

from group_chat_sim.core import GateDecision, Message, Participant, TurnError, run_simulation


PARTICIPANTS = (Participant("lin", "小林", "擅长问问题"), Participant("yu", "小余", "回答简洁"))
EXPERIMENT = Participant("robot", "小舟", "偶尔参与群聊")
SCENARIO = "下班后讨论晚饭。"


class ScriptedLLM:
    def __init__(self, messages, *, selections=None, replies=()):
        self.messages = iter(messages)
        self.selections = iter(selections) if selections is not None else None
        self.replies = iter(replies)
        self.calls = []

    async def plan(self, scenario, participants, experiment, history):
        self.calls.append(("plan", history))
        assert scenario == SCENARIO
        assert participants == PARTICIPANTS and experiment == EXPERIMENT
        return next(self.selections) if self.selections is not None else participants[0].id

    async def speak(self, scenario, participants, experiment, speaker, history):
        self.calls.append(("speak", history))
        assert speaker in participants and speaker != experiment
        return next(self.messages)

    async def reply(self, scenario, participants, experiment, history):
        self.calls.append(("reply", history))
        answer = next(self.replies)
        if isinstance(answer, TurnError):
            raise answer
        return answer


class ScriptedGate:
    def __init__(self, decisions):
        self.decisions = iter(decisions)
        self.history = []

    def decide(self, history):
        self.history.append(history)
        return next(self.decisions)


def settings(llm, gate, events, rounds=1, **overrides):
    return dict({"participants": PARTICIPANTS, "experiment": EXPERIMENT, "scenario": SCENARIO,
                 "rounds": rounds, "llm": llm, "gate": gate, "emit": events.append}, **overrides)


async def test_every_member_message_is_scored_once_and_actual_reply_updates_future_history():
    llm = ScriptedLLM([("小舟，晚饭吃什么？", True), ("我想吃面。", False), ("小舟，还有别的想法吗？", True),
                       ("这句我接着对小林说。", False), ("小舟，你在吗？", True)],
                      selections=["lin", "yu", "lin", "yu", "lin"], replies=["我想吃饺子。", "我也喜欢面。"])
    gate = ScriptedGate([GateDecision(.8, True, "accepted"), GateDecision(.7, True, "accepted"),
                         GateDecision(.1, False, "rejected"), GateDecision(.2, False, "rejected"),
                         GateDecision(None, None, "unavailable")])
    events = []
    summary = await run_simulation(**settings(llm, gate, events, rounds=5))

    assert summary == {"rounds": 5, "member_messages": 5, "evaluated": 4, "skipped": 1,
                       "tp": 1, "fp": 1, "fn": 1, "tn": 1, "precision": .5, "recall": .5, "accuracy": .5,
                       "experiment_reply_attempts": 2, "experiment_messages": 2, "experiment_reply_errors": 0,
                       "expected_replies": 3, "expected_replies_skipped": 1, "generated_expected_replies": 1,
                       "actual_missed_expected_replies": 2}
    assert len(gate.history) == 5
    assert [history[-1].speaker_id for history in gate.history] == ["lin", "yu", "lin", "yu", "lin"]
    assert [event["type"] for event in events] == [
        "member_message", "decision", "experiment_message",
        "member_message", "decision", "experiment_message",
        "member_message", "decision", "member_message", "decision", "member_message", "decision",
    ]
    first_member = Message("lin", "小舟，晚饭吃什么？")
    first_experiment = Message("robot", "我想吃饺子。")
    assert llm.calls[:5] == [("plan", ()), ("speak", ()), ("reply", (first_member,)),
                             ("plan", (first_member, first_experiment)), ("speak", (first_member, first_experiment))]
    assert [field.name for field in fields(Message)] == ["speaker_id", "text"]
    assert all(isinstance(history, tuple) and all(type(item) is Message for item in history)
               for _, history in llm.calls)
    assert all(isinstance(history, tuple) and all(type(item) is Message for item in history)
               for history in gate.history)
    assert [event["correct"] for event in events if event["type"] == "decision"] == [True, False, False, True, None]


@pytest.mark.parametrize("bad_reply,code", [
    (TurnError("服务暂不可用。", code="unavailable"), "unavailable"),
    (" \t", "invalid_experiment_message"),
])
async def test_generation_failure_retains_gate_result_and_does_not_add_a_reply(bad_reply, code):
    llm = ScriptedLLM([("小舟呢？", True), ("大家先点菜吧。", False)], replies=[bad_reply])
    gate = ScriptedGate([GateDecision(1., True, "accepted"), GateDecision(0., False, "rejected")])
    events = []
    result = await run_simulation(**settings(llm, gate, events, rounds=2))

    assert result["tp"] == 1 and result["precision"] == 1.
    assert result["experiment_reply_attempts"] == result["experiment_reply_errors"] == 1
    assert result["experiment_messages"] == 0
    assert result["actual_missed_expected_replies"] == 1
    assert events[2]["type"] == "experiment_reply_error" and events[2]["error_code"] == code
    assert llm.calls[3] == ("plan", (Message("lin", "小舟呢？"),))


async def test_unsupported_cases_do_not_make_confusion_matrix_or_create_correct_silence():
    llm = ScriptedLLM([("今天好热。", False), ("小舟，你要喝水吗？", True)])
    gate = ScriptedGate([GateDecision(None, None, "out of scope"), GateDecision(None, None, "out of scope")])
    events = []
    result = await run_simulation(**settings(llm, gate, events, rounds=2))
    assert result["evaluated"] == 0 and result["skipped"] == 2
    assert all(result[field] == 0 for field in ("tp", "fp", "fn", "tn"))
    assert result["precision"] is result["recall"] is result["accuracy"] is None
    assert result["expected_replies_skipped"] == result["actual_missed_expected_replies"] == 1
    assert events[-1]["correct"] is None


@pytest.mark.parametrize("planned", ["robot", "stranger", [], None])
async def test_planner_cannot_choose_experiment_or_unknown_id(planned):
    llm, gate, events = ScriptedLLM([], selections=[planned]), ScriptedGate([]), []
    with pytest.raises(TurnError) as raised:
        await run_simulation(**settings(llm, gate, events))
    assert raised.value.code == "invalid_planned_speaker"
    assert llm.calls == [("plan", ())] and not gate.history and not events


@pytest.mark.parametrize("invalid", [(" ", False), ("正文", 0), ("正文", "false"), ("正文", None), ("正文",)])
async def test_invalid_member_message_is_not_added_or_classified(invalid):
    llm, gate, events = ScriptedLLM([invalid]), ScriptedGate([]), []
    with pytest.raises(TurnError) as raised:
        await run_simulation(**settings(llm, gate, events))
    assert raised.value.code == "invalid_member_message"
    assert not gate.history and not events


@pytest.mark.parametrize("invalid", [GateDecision(float("nan"), True, "bad"), GateDecision(.5, 1, "bad"),
                                      GateDecision(None, None, "  ")])
async def test_invalid_gate_result_fails_with_the_source_message_preserved(invalid):
    llm, gate, events = ScriptedLLM([("这条判定失败。", True)]), ScriptedGate([invalid]), []
    with pytest.raises(TurnError) as raised:
        await run_simulation(**settings(llm, gate, events))
    assert raised.value.code == "invalid_gate_decision"
    assert len(events) == 1 and events[0]["type"] == "member_message"


@pytest.mark.parametrize("override", [
    {"rounds": 0}, {"rounds": True}, {"scenario": " ", "rounds": 1}, {"participants": PARTICIPANTS[:1]},
    {"experiment": Participant("lin", "另一人", "重复 ID")},
    {"experiment": Participant("other", "小林", "重复显示名")},
])
async def test_invalid_setup_stops_before_the_first_model_call(override):
    llm, gate, events = ScriptedLLM([]), ScriptedGate([]), []
    with pytest.raises(ValueError):
        await run_simulation(**settings(llm, gate, events, **override))
    assert not llm.calls and not gate.history and not events

"""Control a bounded, closed-loop group chat without exposing reference labels."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable, Protocol


@dataclass(frozen=True, slots=True)
class Participant:
    id: str
    name: str
    persona: str


@dataclass(frozen=True, slots=True)
class Message:
    speaker_id: str
    text: str


@dataclass(frozen=True, slots=True)
class GateDecision:
    score: float | None
    should_reply: bool | None
    reason: str


class TurnError(RuntimeError):
    """An expected turn failure with a safe description for logs and the CLI."""

    def __init__(self, message: str, *, code: str = "llm_turn_error"):
        super().__init__(message)
        self.code = code


class TurnLLM(Protocol):
    async def plan(
        self, scenario: str, participants: tuple[Participant, ...], experiment: Participant,
        history: tuple[Message, ...],
    ) -> str: ...

    async def speak(
        self, scenario: str, participants: tuple[Participant, ...], experiment: Participant,
        speaker: Participant, history: tuple[Message, ...],
    ) -> tuple[str, bool]: ...

    async def reply(
        self, scenario: str, participants: tuple[Participant, ...], experiment: Participant,
        history: tuple[Message, ...],
    ) -> str: ...


class Gate(Protocol):
    def decide(self, history: tuple[Message, ...]) -> GateDecision: ...


def _nonempty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_setup(
    participants: tuple[Participant, ...], experiment: Participant, scenario: str, rounds: int,
) -> None:
    if len(participants) < 2:
        raise ValueError("群聊模拟至少需要两名普通参与者。")
    roster = (*participants, experiment)
    for person in roster:
        if not isinstance(person, Participant) or not all(
            _nonempty_text(value) for value in (person.id, person.name, person.persona)
        ):
            raise ValueError("每个角色都需要非空的 ID、显示名和人设。")
    if len({person.id for person in roster}) != len(roster):
        raise ValueError("普通参与者和实验机器人的 ID 必须互不相同。")
    if len({person.name for person in roster}) != len(roster):
        raise ValueError("普通参与者和实验机器人的显示名必须互不相同。")
    if not _nonempty_text(scenario):
        raise ValueError("聊天场景不能为空。")
    if type(rounds) is not int or rounds < 1:
        raise ValueError("普通消息轮数必须为正整数。")


def _validate_decision(decision: GateDecision) -> None:
    if not isinstance(decision, GateDecision):
        raise TurnError("分类器返回了无效判断。", code="invalid_gate_decision")
    if decision.should_reply is not None and type(decision.should_reply) is not bool:
        raise TurnError("分类器判断必须为布尔值或空值。", code="invalid_gate_decision")
    score = decision.score
    if score is not None and (type(score) not in {float, int} or not isfinite(score)):
        raise TurnError("分类器分数必须为有限数字或空值。", code="invalid_gate_decision")
    if not _nonempty_text(decision.reason):
        raise TurnError("分类器判断缺少原因。", code="invalid_gate_decision")


async def run_simulation(
    *, participants: tuple[Participant, ...], experiment: Participant, scenario: str, rounds: int,
    llm: TurnLLM, gate: Gate, emit: Callable[[dict[str, object]], None],
) -> dict[str, int | float | None]:
    """Emit one reference-labelled scoring event per ordinary message.

    Conversation history contains only chat messages. The planner sees replies
    the gate actually caused, so different policies can lead to different later
    messages in separate runs. A successful generation records an action, with
    no assessment of the text's quality. A known experiment generation failure
    is logged and the conversation continues with the existing transcript.
    """
    participants = tuple(participants)
    _validate_setup(participants, experiment, scenario, rounds)
    by_id = {person.id: person for person in participants}
    history: list[Message] = []
    summary = dict.fromkeys((
        "member_messages", "evaluated", "skipped", "tp", "fp", "fn", "tn",
        "experiment_reply_attempts", "experiment_messages", "experiment_reply_errors",
        "expected_replies", "expected_replies_skipped", "generated_expected_replies",
    ), 0)

    for round_number in range(1, rounds + 1):
        before = tuple(history)
        speaker_id = await llm.plan(scenario, participants, experiment, before)
        if not isinstance(speaker_id, str) or speaker_id not in by_id:
            raise TurnError("规划模型必须选择一名普通参与者。", code="invalid_planned_speaker")
        result = await llm.speak(scenario, participants, experiment, by_id[speaker_id], before)
        if not isinstance(result, tuple) or len(result) != 2:
            raise TurnError("普通消息缺少正文或参考标签。", code="invalid_member_message")
        message, expected = result
        if not _nonempty_text(message) or type(expected) is not bool:
            raise TurnError("普通消息需要非空正文和布尔参考标签。", code="invalid_member_message")
        history.append(Message(speaker_id, message))
        summary["member_messages"] += 1
        summary["expected_replies"] += int(expected)
        emit({"type": "member_message", "round": round_number, "speaker_id": speaker_id,
              "text": message, "reply_expected": expected})

        after_member = tuple(history)
        decision = gate.decide(after_member)
        _validate_decision(decision)
        should_reply = decision.should_reply
        if should_reply is None:
            summary["skipped"] += 1
            summary["expected_replies_skipped"] += int(expected)
        else:
            summary["evaluated"] += 1
            if should_reply:
                outcome = "tp" if expected else "fp"
            else:
                outcome = "fn" if expected else "tn"
            summary[outcome] += 1
        emit({"type": "decision", "round": round_number, "speaker_id": speaker_id,
              "score": decision.score, "should_reply": should_reply, "reason": decision.reason,
              "reply_expected": expected, "correct": should_reply == expected if should_reply is not None else None})

        if should_reply is True:
            summary["experiment_reply_attempts"] += 1
            try:
                reply = await llm.reply(scenario, participants, experiment, after_member)
                if not _nonempty_text(reply):
                    raise TurnError("实验机器人没有生成有效正文。", code="invalid_experiment_message")
            except TurnError as exc:
                summary["experiment_reply_errors"] += 1
                emit({"type": "experiment_reply_error", "round": round_number, "speaker_id": experiment.id,
                      "error": str(exc), "error_code": exc.code})
                continue
            history.append(Message(experiment.id, reply))
            summary["experiment_messages"] += 1
            summary["generated_expected_replies"] += int(expected)
            emit({"type": "experiment_message", "round": round_number, "speaker_id": experiment.id, "text": reply})

    tp, fp, fn, tn = (summary[key] for key in ("tp", "fp", "fn", "tn"))
    evaluated = summary["evaluated"]
    return {**summary, "rounds": rounds,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "accuracy": (tp + tn) / evaluated if evaluated else None,
            "actual_missed_expected_replies": summary["expected_replies"] - summary["generated_expected_replies"]}

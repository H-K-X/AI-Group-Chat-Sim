"""Persist an inspectable transcript and replay decisions on unchanged messages."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .core import Message, Participant, _validate_decision


def read_record(path: Path):
    content = path.read_bytes()
    events = [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]
    if (len(events) < 2 or not all(isinstance(event, dict) for event in events)
            or events[0].get("type") != "session" or events[-1].get("type") != "summary"):
        raise ValueError("重放需要有 session 和 summary 的完整 events.jsonl。")
    return events, sha256(content).hexdigest()


def replay_record(events, gate):
    session = events[0]
    ordinary_ids = {person["id"] for person in session["participants"]}
    robot_id = session["experiment"]["id"]
    if robot_id in ordinary_ids:
        raise ValueError("记录中的普通成员和实验机器人的 ID 冲突。")
    history = []
    decisions = []
    counts = Counter(dict.fromkeys(("tp", "fp", "fn", "tn", "skipped", "expected_replies_skipped"), 0))
    reply_allowed = False
    for event in events[1:-1]:
        kind = event.get("type")
        if kind == "member_message":
            text, speaker_id, expected = event.get("text"), event.get("speaker_id"), event.get("reply_expected")
            if (speaker_id not in ordinary_ids or type(expected) is not bool or not isinstance(text, str)
                    or not text.strip() or event.get("round") != len(decisions) + 1):
                raise ValueError("记录中的成员消息、参考标志或轮次无效。")
            history.append(Message(speaker_id, text))
            decision = gate.decide(tuple(history))
            _validate_decision(decision)
            predicted = decision.should_reply
            if predicted is None:
                counts["skipped"] += 1
                counts["expected_replies_skipped"] += int(expected)
            elif predicted:
                counts["tp" if expected else "fp"] += 1
            else:
                counts["fn" if expected else "tn"] += 1
            decisions.append({"round": event["round"], "speaker_id": speaker_id, "text": text,
                              "reply_expected": expected, "should_reply": predicted,
                              "score": decision.score, "reason": decision.reason})
            reply_allowed = True
        elif kind == "experiment_message":
            text = event.get("text")
            if (not reply_allowed or event.get("speaker_id") != robot_id or event.get("round") != len(decisions)
                    or not isinstance(text, str) or not text.strip()):
                raise ValueError("记录中的实验机器人消息或轮次无效。")
            history.append(Message(robot_id, text))
            reply_allowed = False
    if not decisions or len(decisions) != (session.get("rounds")) or len(decisions) != events[-1].get("member_messages"):
        raise ValueError("记录中的成员消息数与运行汇总不一致。")
    tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
    return decisions, {**counts, "member_messages": len(decisions), "evaluated": tp + fp + fn + tn,
                       "precision": tp / (tp + fp) if tp + fp else None,
                       "recall": tp / (tp + fn) if tp + fn else None}


def recorded_experiment(events) -> Participant:
    record = events[0]["experiment"]
    return Participant(record["id"], record["name"], record["persona"])


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_transcript(path: Path, events) -> None:
    session = events[0]
    people = {person["id"]: person["name"] for person in [*session["participants"], session["experiment"]]}
    wording = {True: "接话", False: "沉默", None: "跳过"}
    flags = {event["round"]: event["should_reply"] for event in events if event["type"] == "decision"}
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write("# 群聊模拟记录\n\n")
        for event in events:
            if event["type"] not in {"member_message", "experiment_message"}:
                continue
            turn = event["round"]
            text = " ".join(event["text"].splitlines())
            mark = ""
            if event["type"] == "member_message":
                predicted = wording[flags[turn]] if turn in flags else "尚未评分"
                mark = f" ［作者标注{wording[event['reply_expected']]}，模型{predicted}］"
            f.write(f"**{turn:03} {people[event['speaker_id']]}**　{text}{mark}\n\n")

"""Command-line entry points for configured group chat experiments."""

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tomllib

import httpx
from pydantic import ValidationError

from .config import Settings, load_settings, provider_key
from .core import TurnError, run_simulation
from .gates import load_gate
from .llm import ChatCompletionGenerator
from .records import read_record, recorded_experiment, replay_record, write_json, write_transcript
from .roles import StructuredTurnLLM


def gate_for(settings, settings_path, allow_local_code=False, experiment=None):
    gate = settings.gate
    parent = settings_path.resolve().parent
    model_path = (parent / gate.model_path).resolve() if gate.model_path else None
    entrypoint = gate.entrypoint
    if entrypoint:
        location, separator, factory = entrypoint.rpartition(":")
        if separator and location.lower().endswith(".py"):
            entrypoint = f"{(parent / location).resolve()}:{factory}"
    return load_gate(gate.kind, model_path=model_path, entrypoint=entrypoint,
                     threshold=gate.threshold, nickname_only=gate.nickname_only,
                     experiment=experiment or settings.experiment.participant(),
                     options=gate.options, allow_local_code=allow_local_code)


def role_settings(settings):
    return {"planner": settings.planner, "experiment": settings.experiment,
            **{f"member:{person.id}": person for person in settings.participants}}


def referenced_providers(settings):
    return {role.provider for role in role_settings(settings).values()}


def make_roles(settings, client, keys):
    adapters, models = {}, {}
    for role_id, role in role_settings(settings).items():
        provider = settings.providers[role.provider]
        model = role.model or provider.model
        adapters[role_id] = ChatCompletionGenerator(endpoint=provider.endpoint, model=model,
                                                     api_key=keys[role.provider], client=client,
                                                     timeout=provider.timeout_seconds,
                                                     max_attempts=provider.max_attempts)
        models[role_id] = model
    members = {person.id: adapters[f"member:{person.id}"] for person in settings.participants}
    return StructuredTurnLLM(adapters["planner"], members, adapters["experiment"], retry_json_format=True), models


async def run_logged(settings, llm, gate, *, mode, models, output):
    output.mkdir(parents=True, exist_ok=False)
    participants = tuple(person.participant() for person in settings.participants)
    experiment = settings.experiment.participant()
    events = []
    with (output / "events.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        def emit(event):
            log.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            log.flush()
            events.append(event)

        emit({"type": "session", "mode": mode, "rounds": settings.rounds, "scenario": settings.scenario,
              "participants": [asdict(person) for person in participants], "experiment": asdict(experiment),
              "role_models": models, "classifier": gate.metadata})
        try:
            summary = await run_simulation(participants=participants, experiment=experiment, scenario=settings.scenario,
                                           rounds=settings.rounds, llm=llm, gate=gate, emit=emit)
        except (Exception, asyncio.CancelledError) as error:
            emit({"type": "session_error", "error_code": error.code if isinstance(error, TurnError) else type(error).__name__})
            raise
        else:
            emit({"type": "summary", **summary})
            write_json(output / "summary.json", summary)
        finally:
            write_transcript(output / "transcript.md", events)
    return summary


async def run_live(settings, gate, output):
    keys = {name: provider_key(settings.providers[name]) for name in referenced_providers(settings)}
    async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as client:
        llm, models = make_roles(settings, client, keys)
        return await run_logged(settings, llm, gate, mode="llm", models=models, output=output)


class DemoTurns:
    """Fixed messages that exercise both accepted and rejected decisions."""

    lines = (("周六下午大家几点到？", False), ("小舟，你能帮我们想一个桌游吗？", True),
             ("外卖我来安排。", False), ("小舟，再推荐一个适合三个人的吧。", True))

    async def plan(self, scenario, participants, experiment, history):
        count = sum(m.speaker_id != experiment.id for m in history)
        return participants[count % len(participants)].id

    async def speak(self, scenario, participants, experiment, speaker, history):
        count = sum(m.speaker_id != experiment.id for m in history)
        return self.lines[count]

    async def reply(self, scenario, participants, experiment, history):
        return "可以选一款规则简单的合作游戏，先确认人数再挑。"


async def run_demo(output):
    settings = Settings.model_validate({
        "rounds": 4, "scenario": "周末桌游安排",
        "providers": {"main": {"endpoint": "http://localhost/v1/chat/completions", "model": "scripted"}},
        "planner": {}, "experiment": {"id": "bot", "name": "小舟", "persona": "群聊助手"},
        "participants": [{"id": "lin", "name": "小林", "persona": "组织活动"},
                         {"id": "he", "name": "阿禾", "persona": "关注人数"}],
        "gate": {"kind": "keyword"},
    })
    gate = gate_for(settings, Path.cwd() / "demo.toml")
    return await run_logged(settings, DemoTurns(), gate, mode="scripted", models={}, output=output)


def _parser():
    parser = argparse.ArgumentParser(description="多 LLM 群聊接话实验")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="运行不需要 API 的固定示例")
    demo.add_argument("--output", type=Path, required=True)
    for name, description in (("run", "使用真实 LLM 运行对话"), ("check", "本地验证实验配置"),
                              ("replay", "在原聊天记录上离线重放分类器")):
        command = commands.add_parser(name, help=description)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--allow-local-code", action="store_true", help="信任指定的 Python 插件或 joblib 模型")
        if name != "check":
            command.add_argument("--output", type=Path, required=True)
        if name == "replay":
            command.add_argument("--events", type=Path, required=True)
    return parser


def _run(args):
    if args.command == "demo":
        return asyncio.run(run_demo(args.output))
    settings = load_settings(args.config)
    if args.command == "replay":
        events, digest = read_record(args.events)
        gate = gate_for(settings, args.config, args.allow_local_code, recorded_experiment(events))
        decisions, summary = replay_record(events, gate)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, {"source_events_sha256": digest, "classifier": gate.metadata,
                                 "summary": summary, "decisions": decisions})
        return summary
    gate = gate_for(settings, args.config, args.allow_local_code)
    if args.command == "check":
        for name in sorted(referenced_providers(settings)):
            provider_key(settings.providers[name])
        return {"ready": True, "rounds": settings.rounds, "participants": len(settings.participants),
                "providers": sorted(referenced_providers(settings)), "classifier": gate.metadata}
    return asyncio.run(run_live(settings, gate, args.output))


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        result = _run(args)
    except ValidationError as error:
        for item in error.errors(include_url=False, include_context=False, include_input=False):
            field = ".".join(map(str, item["loc"])) or "settings"
            print(f"配置校验失败：{field} ({item['type']})", file=sys.stderr)
        return 2
    except tomllib.TOMLDecodeError:
        print("配置文件不是有效的 TOML。", file=sys.stderr)
        return 2
    except TurnError as error:
        print(f"模拟停止（{error.code}）。{error}", file=sys.stderr)
        return 2
    except (ValueError, OSError, KeyError) as error:
        print(f"无法完成实验：{error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0

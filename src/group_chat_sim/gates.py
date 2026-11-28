"""Load a trusted reply classifier and expose its visible input and decision scope."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
from importlib import import_module, util
import io
import math
from pathlib import Path
import sys

from .core import GateDecision, Message, Participant, TurnError


@dataclass(slots=True)
class ConfiguredGate:
    metadata: dict[str, object]
    _decide: Callable[[tuple[Message, ...]], GateDecision]
    _experiment: Participant
    _nickname_only: bool

    def decide(self, history: tuple[Message, ...]) -> GateDecision:
        if not history or history[-1].speaker_id == self._experiment.id:
            raise TurnError("接话判定需要一条普通成员消息。", code="invalid_gate_input")
        if self._nickname_only and self._experiment.name not in history[-1].text:
            return GateDecision(None, None, "outside_nickname_scope")
        return self._decide(history)


def _require_options(options: dict, *allowed: str) -> None:
    if options.keys() - set(allowed):
        raise ValueError("当前分类器配置包含不支持的 options 字段。")


def _threshold(value: float | None, *, probability: bool = False) -> float:
    try:
        if type(value) not in {int, float} or not math.isfinite(value):
            raise ValueError
        number = float(value)
    except (ValueError, OverflowError):
        raise ValueError("分类器需要一个有限数值的 threshold。") from None
    if probability and not 0 <= number <= 1:
        raise ValueError("概率分类器的 threshold 必须在 0 到 1 之间。")
    return number


def _decision(score: float, threshold: float) -> GateDecision:
    should_reply = score >= threshold
    return GateDecision(score, should_reply,
                        "score_at_or_above_threshold" if should_reply else "score_below_threshold")


def _artifact(path: Path | None, *, required: bool) -> Path | None:
    if path is None:
        if required:
            raise ValueError("当前分类器需要 model_path。")
        return None
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError("model_path 必须指向一个可读取的模型文件。")
    return path


def _metadata(kind: str, *, threshold: float | None, nickname_only: bool, path: Path | None = None,
              digest: str | None = None) -> dict[str, object]:
    result = {"kind": kind, "threshold": threshold, "scope": "nickname_only" if nickname_only else "all_members"}
    if path is not None:
        result.update(model_path=str(path), model_sha256=digest)
    return result


def _keyword_gate(experiment: Participant, threshold, options):
    _require_options(options, "keywords")
    words = options.get("keywords", [experiment.name])
    if not isinstance(words, list) or not words or any(not isinstance(word, str) or not word.strip() for word in words):
        raise ValueError("options.keywords 必须是至少一个非空字符串组成的列表。")
    keywords = tuple(word.strip() for word in words)
    cutoff = _threshold(0.5 if threshold is None else threshold, probability=True)

    def decide(history):
        score = float(any(keyword in history[-1].text for keyword in keywords))
        return _decision(score, cutoff)

    return decide, cutoff


def _joblib_gate(model_path, threshold, options):
    _require_options(options, "score")
    mode = options.get("score", "probability")
    if mode not in ("probability", "margin"):
        raise ValueError("options.score 只能是 probability 或 margin。")
    cutoff = _threshold(threshold, probability=mode == "probability")
    path = _artifact(model_path, required=True)
    try:
        import joblib
        import numpy as np
    except ImportError:
        raise ValueError("加载 joblib 模型需要安装此项目的 sklearn 可选依赖。") from None
    raw = path.read_bytes()
    try:
        model = joblib.load(io.BytesIO(raw))
        classes = np.asarray(model.classes_)
        if classes.ndim != 1 or classes.dtype.kind not in "iu" or set(classes.tolist()) != {0, 1} or len(classes) != 2:
            raise ValueError
        positive_index = classes.tolist().index(1)
        infer = model.predict_proba if mode == "probability" else model.decision_function
        if not callable(infer):
            raise ValueError
    except Exception:
        raise ValueError("无法加载 joblib 分类器。请核对训练依赖、0/1 标签和所选评分接口。") from None

    def decide(history):
        try:
            values = np.asarray(infer([history[-1].text]), dtype=float)
            if mode == "probability":
                if values.shape != (1, 2) or not ((0 <= values) & (values <= 1)).all():
                    raise ValueError
                score = float(values[0, positive_index])
            else:
                if values.shape != (1,):
                    raise ValueError
                # sklearn's binary margin increases toward classes_[1].
                score = float(values[0]) * (1 if positive_index == 1 else -1)
            if not math.isfinite(score):
                raise ValueError
        except Exception:
            raise TurnError("文本分类失败。模型应接受一条正文组成的 list[str] 并返回有限分数。",
                            code="joblib_gate_failed") from None
        return _decision(score, cutoff)

    return decide, cutoff, mode, path, hashlib.sha256(raw).hexdigest()


def _python_factory(entrypoint: str):
    module_ref, separator, function = entrypoint.rpartition(":")
    if not separator or not module_ref or not function.isidentifier():
        raise ValueError("entrypoint 必须使用 module:function 或 path.py:function 格式。")
    plugin_path = None
    source_digest = None
    try:
        if module_ref.lower().endswith(".py"):
            plugin_path = Path(module_ref).resolve(strict=True)
            source = plugin_path.read_bytes()
            source_digest = hashlib.sha256(source).hexdigest()
            module_id = hashlib.sha256(str(plugin_path).encode("utf-8") + b"\0" + source).hexdigest()
            module_name = "_group_chat_gate_" + module_id
            spec = util.spec_from_file_location(module_name, plugin_path)
            if spec is None or spec.loader is None:
                raise ImportError
            module = util.module_from_spec(spec)
            old = sys.modules.get(module_name)
            sys.modules[module_name] = module
            try:
                # Compile the exact source bytes recorded in metadata.
                exec(compile(source, str(plugin_path), "exec"), module.__dict__)
            except BaseException:
                if old is None:
                    sys.modules.pop(module_name, None)
                else:
                    sys.modules[module_name] = old
                raise
        else:
            module = import_module(module_ref)
        factory = getattr(module, function)
        if not callable(factory):
            raise TypeError
    except Exception:
        raise ValueError("无法导入 Python 分类器入口。请核对文件、模块、工厂名称和依赖。") from None
    return factory, plugin_path, source_digest


def _python_gate(model_path, entrypoint, threshold, experiment, options):
    if not isinstance(entrypoint, str):
        raise ValueError("Python 分类器需要 entrypoint。")
    path = _artifact(model_path, required=False)
    cutoff = None if threshold is None else _threshold(threshold)
    digest = None
    if path is not None:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    factory, plugin_path, plugin_digest = _python_factory(entrypoint)
    try:
        gate = factory(model_path=path, threshold=cutoff, experiment=experiment, options=dict(options))
        infer = gate.decide
        if not callable(infer):
            raise TypeError
    except Exception:
        raise ValueError("Python 分类器工厂初始化失败。请核对模型和工厂参数，工厂应返回带 decide 方法的对象。") from None

    def decide(history):
        try:
            return infer(history)
        except Exception:
            raise TurnError("Python 分类器执行失败。", code="python_gate_failed") from None

    return decide, cutoff, path, digest, plugin_path, plugin_digest


def load_gate(kind: str, *, model_path: Path | None = None, entrypoint: str | None = None,
              threshold: float | None = None, nickname_only: bool = False,
              experiment: Participant, options: dict | None = None, allow_local_code: bool = False) -> ConfiguredGate:
    """Load a configured local scorer before opening a generation session."""
    if options is None:
        options = {}
    if not isinstance(options, dict) or type(nickname_only) is not bool:
        raise ValueError("options 必须是一个表，nickname_only 必须是布尔值。")
    if kind in ("joblib", "python") and allow_local_code is not True:
        raise ValueError("joblib 和 Python 插件会执行本地代码。确认来源后使用 --allow-local-code。")
    if kind != "python" and entrypoint is not None:
        raise ValueError("只有 Python 分类器支持 entrypoint。")

    if kind == "keyword":
        if model_path is not None:
            raise ValueError("关键词分类器不使用 model_path。")
        infer, cutoff = _keyword_gate(experiment, threshold, options)
        metadata = _metadata(kind, threshold=cutoff, nickname_only=nickname_only)
    elif kind == "joblib":
        infer, cutoff, mode, path, digest = _joblib_gate(model_path, threshold, options)
        metadata = _metadata(kind, threshold=cutoff, nickname_only=nickname_only, path=path, digest=digest)
        metadata["score_kind"] = mode
    elif kind == "python":
        infer, cutoff, path, digest, source, source_digest = _python_gate(
            model_path, entrypoint, threshold, experiment, options,
        )
        metadata = _metadata(kind, threshold=cutoff, nickname_only=nickname_only, path=path, digest=digest)
        metadata["entrypoint"] = entrypoint
        if source is not None:
            metadata.update(plugin_path=str(source), plugin_sha256=source_digest)
    elif kind == "frozen":
        _require_options(options)
        if threshold is not None:
            raise ValueError("冻结模型从工件读取原门槛。请删除配置中的 threshold。")
        from .frozen import load_frozen_gate

        gate = load_frozen_gate(_artifact(model_path, required=True), experiment)
        infer = gate.decide
        metadata = {**gate.metadata, "kind": kind}
        if nickname_only:
            metadata["nickname_only_override"] = True
    else:
        raise ValueError("不支持的 gate.kind。")
    return ConfiguredGate(metadata, infer, experiment, nickname_only)

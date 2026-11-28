"""Example of connecting a contextual, trained sklearn pipeline through a factory.

Example configuration (paths are relative to the configuration file):

    [gate]
    kind = "python"
    entrypoint = "examples/custom_gate.py:load_gate"
    model_path = "my-trained-context-pipeline.joblib"
    threshold = 0.7
    [gate.options]
    history_messages = 6

The example pipeline receives a list of dictionaries with `current`,
`previous_text` and `previous_is_bot` fields and predicts classes 0 and 1.
Adapt that input shape to match the feature extractor used in training.
Run trusted model/config combinations with `--allow-local-code`.
"""

import joblib

from group_chat_sim.core import GateDecision


def load_gate(*, model_path, threshold, experiment, options):
    if model_path is None or threshold is None or not 0 <= threshold <= 1:
        raise ValueError("This example needs a trained pipeline and a probability threshold")
    history_messages = options.get("history_messages", 6)
    if type(history_messages) is not int or not 0 <= history_messages <= 100:
        raise ValueError("history_messages must be an integer between 0 and 100")
    pipeline = joblib.load(model_path)
    positive_index = list(pipeline.classes_).index(1)

    class ContextualGate:
        def decide(self, history):
            previous = history[-history_messages - 1:-1]
            row = {
                "current": history[-1].text,
                "previous_text": "\n".join(message.text for message in previous),
                "previous_is_bot": bool(previous and previous[-1].speaker_id == experiment.id),
            }
            score = float(pipeline.predict_proba([row])[0, positive_index])
            should_reply = score >= threshold
            return GateDecision(score, should_reply,
                                "score_at_or_above_threshold" if should_reply else "score_below_threshold")

    return ContextualGate()

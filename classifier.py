"""Tier-1 function classifier for SE-Harness-Routing.

The research design calls for a calibrated fine-tuned classifier; the local
prototype provides a deterministic keyword classifier plus an optional
LLM-backed classifier that routes through a model adapter. Both return a
(function, confidence) pair over the phase-1 label set in tasks.FUNCTIONS.
"""

import re

from tasks import FUNCTIONS


KEYWORDS = {
    "requirements-gen": (
        "requirement", "요구사항", "shall ", "stakeholder", "specification",
        "기능 명세", "명세", "요구",
    ),
    "code-modify": (
        "code", "코드", "bug", "fix", "수정", "test", "함수", "구현", "refactor",
        "patch", "compile", "error", "버그",
    ),
}

DEFAULT_FUNCTION = "code-modify"
MIN_CONFIDENCE = 0.5


class HeuristicClassifier:
    """Keyword-count classifier. Deterministic; no model calls."""

    def classify(self, task):
        text = task.request.lower()
        scores = {f: sum(text.count(k) for k in KEYWORDS[f]) for f in FUNCTIONS}
        total = sum(scores.values())
        if total == 0:
            return DEFAULT_FUNCTION, MIN_CONFIDENCE
        best = max(FUNCTIONS, key=lambda f: (scores[f], f == DEFAULT_FUNCTION))
        return best, max(MIN_CONFIDENCE, scores[best] / total)


class LLMClassifier:
    """Routes classification through a model adapter (e.g. a cheap spec).

    The adapter is asked to answer with exactly one label; unrecognized replies
    fall back to the heuristic classifier and confidence MIN_CONFIDENCE.
    """

    def __init__(self, adapter, fallback=None):
        self.adapter = adapter
        self.fallback = fallback or HeuristicClassifier()

    def classify(self, task):
        labels = ", ".join(FUNCTIONS)
        messages = [
            {"role": "system", "content":
             "Classify the systems-engineering AI request into exactly one function label. "
             f"Reply with only the label: {labels}."},
            {"role": "user", "content": task.request},
        ]
        response = self.adapter.complete(messages, {"task_id": task.task_id, "step": 0, "budget": 1})
        text = response["text"].strip().lower()
        for function in FUNCTIONS:
            if re.fullmatch(re.escape(function), text):
                return function, 0.9
        return self.fallback.classify(task)

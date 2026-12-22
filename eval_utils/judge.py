"""A small, reusable Claude judge, and the Verdict type every judge returns.

Binary pass/fail is used on purpose: it is easier to check against your own
labels than a 1-to-5 scale, where judges drift.
"""

import json
import re
from typing import NamedTuple

from anthropic import Anthropic

from eval_utils.config import JUDGE_MODEL


class Verdict(NamedTuple):
    """One judgment. score: 1/0 for pass/fail checks, 0-1 for DeepEval, None for not applicable."""
    score: float | None
    reason: str = ""

    def passed(self, threshold: float = 1.0) -> bool | None:
        return None if self.score is None else self.score >= threshold


NOT_APPLICABLE = Verdict(None, "Not applicable to this case")

JUDGE_SYSTEM = (
    "You are a strict, careful grader. Follow the grading rules exactly. "
    'Reply with JSON only, in this shape: {"reasoning": "<one or two sentences>", "score": 0 or 1}'
)

_client = None


def _get_client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic()  # reads ANTHROPIC_API_KEY
    return _client


def judge(prompt: str) -> Verdict:
    """Ask Claude to grade. Returns Verdict(1 or 0, reasoning)."""
    response = _get_client().messages.create(
        model=JUDGE_MODEL,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2000,  # leaves room for the model's thinking before the JSON
    )
    from eval_utils.costs import JUDGE_USAGE, call_from_anthropic
    JUDGE_USAGE.add(JUDGE_MODEL, call_from_anthropic(response))   # for the report's cost section
    text = "".join(b.text for b in response.content if b.type == "text")
    return parse_verdict(text)


def parse_verdict(text: str) -> Verdict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Judge did not return JSON: {text[:200]!r}")
    data = json.loads(match.group(0))
    score = int(data["score"])
    if score not in (0, 1):
        raise ValueError(f"Judge score must be 0 or 1, got {score}")
    return Verdict(score, str(data.get("reasoning", "")).strip())

"""A small, reusable Claude judge: send a grading prompt, get back a pass/fail score and a reason.

Binary pass/fail is used on purpose: it is easier to check against your own labels
later than a 1-to-5 scale, where judges drift.
"""

import json
import re

from anthropic import Anthropic

from evals.config import JUDGE_MODEL

_client = None

JUDGE_SYSTEM = (
    "You are a strict, careful grader for a question-answering system. "
    "Follow the grading rules exactly. Reply with JSON only, in this shape: "
    '{"reasoning": "<one or two sentences>", "score": 0 or 1}'
)


def _get_client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic()  # reads ANTHROPIC_API_KEY
    return _client


def judge(prompt: str) -> tuple[int, str]:
    """Return (score, reasoning). Score is 1 for pass, 0 for fail."""
    response = _get_client().messages.create(
        model=JUDGE_MODEL,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2000,  # leaves room for the model's thinking before the JSON
    )
    text = "".join(b.text for b in response.content if b.type == "text")
    return parse_verdict(text)


def parse_verdict(text: str) -> tuple[int, str]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Judge did not return JSON: {text[:200]!r}")
    data = json.loads(match.group(0))
    score = int(data["score"])
    if score not in (0, 1):
        raise ValueError(f"Judge score must be 0 or 1, got {score}")
    return score, str(data.get("reasoning", "")).strip()

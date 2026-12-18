"""Pytest-style quality gate with DeepEval: each golden question is a test that must pass.

Run:   deepeval test run tests/test_rag_deepeval.py
       (or plain:  pytest tests/test_rag_deepeval.py)

This is the form you'd run in CI later: the build fails if answers stop being
faithful or correct. It scores the saved results/outputs.jsonl.
"""

import sys
from pathlib import Path

import pytest
from deepeval import assert_test
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
load_dotenv()

from deepeval.models import AnthropicModel  # noqa: E402

from evals.config import JUDGE_MODEL  # noqa: E402
from evals.deepeval_eval import UNANSWERABLE, build_metrics, to_test_case  # noqa: E402
from evals.generate import load_outputs  # noqa: E402

RECORDS = [r for r in load_outputs() if not r.get("error")]
ANSWERABLE_METRICS, UNANSWERABLE_METRICS = build_metrics(AnthropicModel(model=JUDGE_MODEL))


@pytest.mark.parametrize("record", RECORDS, ids=[r["id"] for r in RECORDS])
def test_rag_answer(record):
    metrics = UNANSWERABLE_METRICS if record["category"] == UNANSWERABLE else ANSWERABLE_METRICS
    assert_test(to_test_case(record), metrics)

"""DeepEval plug-in: score the saved outputs with DeepEval's RAG metrics.

Metrics (each scores 0 to 1; a case passes at or above THRESHOLD):
  faithfulness          claims in the answer are supported by the retrieved chunks
  answer_relevancy      the answer addresses the question
  contextual_precision  relevant chunks are ranked above irrelevant ones
  contextual_recall     the chunks contain what the reference answer needs
  correctness           GEval: the answer matches the reference answer

Retrieval and relevancy metrics are skipped for unanswerable questions
(there is nothing to retrieve), and their score is left empty.
"""

import pandas as pd
from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig, ErrorConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import AnthropicModel
from deepeval.test_case import LLMTestCase

try:  # renamed in DeepEval 4.x
    from deepeval.test_case import SingleTurnParams as Params
except ImportError:  # older DeepEval
    from deepeval.test_case import LLMTestCaseParams as Params

from evals.config import JUDGE_MODEL, RESULTS_DIR
from evals.generate import load_outputs

THRESHOLD = 0.7
UNANSWERABLE = "unanswerable"

CORRECTNESS_CRITERIA = (
    "Judge whether the actual output is correct compared with the expected output. "
    "It is correct if it contains the key facts of the expected output and does not contradict it; "
    "extra correct detail is fine. If the expected output says the information is not available, "
    "the actual output is correct only if it clearly says it does not know."
)


def build_metrics(judge) -> tuple[list, list]:
    """Return (metrics for answerable questions, metrics for unanswerable questions)."""
    faithfulness = FaithfulnessMetric(threshold=THRESHOLD, model=judge)
    correctness = GEval(
        name="correctness",
        criteria=CORRECTNESS_CRITERIA,
        evaluation_params=[Params.INPUT, Params.ACTUAL_OUTPUT, Params.EXPECTED_OUTPUT],
        threshold=THRESHOLD,
        model=judge,
    )
    answerable = [
        faithfulness,
        AnswerRelevancyMetric(threshold=THRESHOLD, model=judge),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=judge),
        ContextualRecallMetric(threshold=THRESHOLD, model=judge),
        correctness,
    ]
    unanswerable = [faithfulness, correctness]
    return answerable, unanswerable


def to_test_case(record: dict) -> LLMTestCase:
    return LLMTestCase(
        name=record["id"],
        input=record["question"],
        actual_output=record["answer"],
        expected_output=record["reference_answer"],
        retrieval_context=record["contexts"] or ["(no chunks retrieved)"],
        metadata={"category": record["category"]},
    )


def _metric_key(name: str) -> str:
    """'Contextual Precision' -> 'contextual_precision', 'correctness [GEval]' -> 'correctness'."""
    return name.split("[")[0].strip().lower().replace(" ", "_")


def run_deepeval(limit: int = 0) -> pd.DataFrame:
    records = load_outputs()
    if limit:
        records = records[:limit]
    records = [r for r in records if not r.get("error")]
    category = {r["id"]: r["category"] for r in records}

    judge = AnthropicModel(model=JUDGE_MODEL)
    answerable_metrics, unanswerable_metrics = build_metrics(judge)
    groups = [
        ([to_test_case(r) for r in records if r["category"] != UNANSWERABLE], answerable_metrics),
        ([to_test_case(r) for r in records if r["category"] == UNANSWERABLE], unanswerable_metrics),
    ]

    rows = []
    for test_cases, metrics in groups:
        if not test_cases:
            continue
        result = evaluate(
            test_cases=test_cases,
            metrics=metrics,
            async_config=AsyncConfig(max_concurrent=5),       # gentle on API rate limits
            display_config=DisplayConfig(print_results=False),
            error_config=ErrorConfig(ignore_errors=True),     # one failed judge call doesn't stop the run
        )
        for tr in result.test_results:
            row = {"id": tr.name, "category": category.get(tr.name, "")}
            for md in tr.metrics_data or []:
                key = _metric_key(md.name)
                row[key] = md.score
                row[f"{key}_reason"] = md.reason or md.error or ""
            rows.append(row)

    df = pd.DataFrame(rows).sort_values("id")
    score_cols = [c for c in df.columns if c not in ("id", "category") and not c.endswith("_reason")]
    df = df[["id", "category"] + score_cols + [f"{c}_reason" for c in score_cols]]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "deepeval_scores.csv"
    df.to_csv(out, index=False)

    print(f"\nAverage scores (0 to 1, n/a excluded; pass threshold {THRESHOLD}):")
    print(df[score_cols].mean(numeric_only=True).round(2).to_string())
    print(f"\nPass rate at threshold {THRESHOLD}:")
    print((df[score_cols] >= THRESHOLD).where(df[score_cols].notna()).mean().round(2).to_string())
    print(f"\nPer-question scores and the judge's reasons saved to {out}")
    return df

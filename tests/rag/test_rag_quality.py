"""RAG app quality: one test per golden question in testData.rag.golden.

Each test runs every chosen judge, records all scores, and fails only on the
gate metrics: a wrong answer or an unsupported claim. Retrieval, relevance and
conciseness are recorded for the report but don't fail the test.

Run:   pytest tests/rag                    # all judges
       pytest tests/rag --judges claude    # Claude judge only (cheaper)
       pytest tests/rag -k q07             # one question
       pytest tests/rag --reuse-outputs    # re-score saved answers, don't call the app
"""

import pytest

from eval_utils.config import DEEPEVAL_THRESHOLD
from eval_utils.costs import cost_of
from eval_utils.rag_judges import RAG_CLAUDE_JUDGES
from eval_utils.test_data import testData

pytestmark = [pytest.mark.llm, pytest.mark.rag]

# (judge key, threshold): a failing score on any of these fails the test.
GATES = [
    ("claude_correctness", 1),
    ("claude_groundedness", 1),
    ("deepeval_correctness", DEEPEVAL_THRESHOLD),
    ("deepeval_faithfulness", DEEPEVAL_THRESHOLD),
]


@pytest.mark.langsmith(test_suite_name="rag-golden")
@pytest.mark.parametrize("case", testData.rag.golden, ids=lambda c: c.id)
def test_rag_answer(case, rag_outputs, judges, score):
    output = rag_outputs.get(case)
    _log_io(case, output)
    score.metrics("rag", case, output)          # tokens, cost and latency for the report

    verdicts = {}
    if "claude" in judges:
        for name, judge_fn in RAG_CLAUDE_JUDGES.items():
            verdicts[f"claude_{name}"] = score("rag", case, f"claude_{name}", judge_fn(case, output))
    if "deepeval" in judges:
        from eval_utils.deepeval_metrics import rag_metrics
        for name, verdict in rag_metrics(case, output).items():
            verdicts[f"deepeval_{name}"] = score("rag", case, f"deepeval_{name}", verdict)

    failed = [f"{key} = {verdicts[key].score}: {verdicts[key].reason}"
              for key, threshold in GATES
              if key in verdicts and verdicts[key].passed(threshold) is False]
    assert not failed, f"{case.id}: {case.question}\nAnswer: {output['answer']}\n" + "\n".join(failed)


def _log_io(case, output):
    try:
        from langsmith import testing as t
        t.log_inputs({"question": case.question})
        t.log_reference_outputs({"answer": case.reference_answer})
        t.log_outputs({"answer": output["answer"], "contexts": output["contexts"],
                       "cost_usd": cost_of(output.get("usage")), "latency_s": output.get("latency_s")})
    except Exception:
        pass

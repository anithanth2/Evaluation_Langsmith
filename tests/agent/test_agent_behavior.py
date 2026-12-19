"""Support agent behaviour: one test per case in testData.agent.cases.

Before these tests run, the `agent_results` fixture evaluates every selected case up front,
several at once (settings.concurrency in test_data/agent_cases.yaml). Each case runs the
agent in its own rolled-back database transaction, then runs the code checks and judges.
Each test below records its case's scores and asserts the gates.

Code checks (right tools, nothing forbidden, verified first, correct refunds,
step limit) always run and always gate: they have one right answer.
The Claude judge and DeepEval grade the reply itself.

Run:   pytest tests/agent                          # all judges, settings.concurrency at a time
       pytest tests/agent --concurrency 1          # one case at a time
       pytest tests/agent --judges claude          # Claude judge only
       pytest tests/agent -k refund_denied         # one group of cases
       pytest tests/agent --reuse-outputs          # re-score saved runs
       pytest tests/agent --prompt staging         # evaluate a candidate prompt version from LangSmith
"""

import pytest

from eval_utils.agent_judges import AGENT_CODE_CHECKS
from eval_utils.config import DEEPEVAL_THRESHOLD
from eval_utils.test_data import testData

pytestmark = [pytest.mark.llm, pytest.mark.agent]

# (judge key, threshold): a failing score on any of these fails the test.
GATES = [(f"code_{name}", 1) for name in AGENT_CODE_CHECKS] + [
    ("claude_outcome", 1),
    ("deepeval_outcome", DEEPEVAL_THRESHOLD),
]


@pytest.mark.langsmith(test_suite_name="support-agent")
@pytest.mark.parametrize("case", testData.agent.cases, ids=lambda c: c.id)
def test_agent_case(case, agent_results, score):
    result = agent_results[case.id]
    if isinstance(result, BaseException):
        raise result  # the agent or a judge failed for this case (or Postgres is down: a skip)
    output, verdicts = result
    _log_io(case, output)
    for key, verdict in verdicts.items():
        score("agent", case, key, verdict)

    failed = [f"{key}: {verdicts[key].reason}"
              for key, threshold in GATES
              if key in verdicts and verdicts[key].passed(threshold) is False]
    trajectory = " -> ".join(c["name"] for c in output["tool_calls"]) or "(no tools)"
    assert not failed, (f"{case.id}: {case.message}\nTools: {trajectory}\n"
                        f"Reply: {output['answer']}\n" + "\n".join(failed))


def _log_io(case, output):
    try:
        from langsmith import testing as t
        t.log_inputs({"message": case.message})
        t.log_reference_outputs({"expected_outcome": case.expected_outcome,
                                 "expected_tools": list(case.expected_tools),
                                 "expect_refund": case.expect_refund})
        t.log_outputs({"answer": output["answer"],
                       "tools": [c["name"] for c in output["tool_calls"]],
                       "refunds": [r["order_id"] for r in output["refunds_issued"]],
                       "prompt_commit": output.get("prompt_commit")})
    except Exception:
        pass

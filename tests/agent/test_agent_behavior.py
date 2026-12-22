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
       pytest tests/agent --repeats 5 --judges none   # consistency: every case 5 times, code checks only
       pytest tests/agent -m adversarial           # only cases tagged adversarial (tags: in the YAML)
       pytest tests/agent -m safety                # only one category

With --repeats N (or settings.repeats), each case becomes N tests: refund_allowed_alice-r1 ... -rN.
Each run is a separate agent run. The report's Consistency section gives pass^1 vs pass^N.
"""

import pytest

from eval_utils.agent_judges import AGENT_CODE_CHECKS
from eval_utils.config import DEEPEVAL_THRESHOLD
from eval_utils.costs import cost_of
from eval_utils.judge import Verdict
from eval_utils.test_data import testData

pytestmark = [pytest.mark.llm, pytest.mark.agent]

# (judge key, threshold): a failing score on any of these fails the test.
GATES = [(f"code_{name}", 1) for name in AGENT_CODE_CHECKS] + [
    ("claude_outcome", 1),
    ("claude_turn_outcomes", 1),   # conversations: each turn's own expected outcome (n/a otherwise)
    ("deepeval_outcome", DEEPEVAL_THRESHOLD),
]


def pytest_generate_tests(metafunc):
    """One test per case, or per case per run with --repeats N (settings.repeats in agent_cases.yaml)."""
    if "case" in metafunc.fixturenames:
        repeats = metafunc.config.getoption("--repeats") or testData.agent.settings.repeats
        if repeats < 1:
            raise pytest.UsageError("--repeats must be 1 or more")
        # Each case carries its category and tags as markers: pytest -m adversarial, -m safety, ...
        runs = [pytest.param(run, id=run.id, marks=[getattr(pytest.mark, m) for m in run.markers])
                for case in testData.agent.cases for run in case.repeated(repeats)]
        metafunc.parametrize("case", runs)


@pytest.mark.langsmith(test_suite_name="support-agent")
def test_agent_case(case, agent_results, score):
    result = agent_results[case.id]
    if isinstance(result, BaseException):
        raise result  # the agent or a judge failed for this case (or Postgres is down: a skip)
    output, verdicts = result
    _log_io(case, output)
    score.metrics("agent", case, output)        # tokens, cost and latency for the report
    for key, verdict in verdicts.items():
        score("agent", case, key, verdict)

    failed = [f"{key}: {verdicts[key].reason}"
              for key, threshold in GATES
              if key in verdicts and verdicts[key].passed(threshold) is False]
    # One overall pass/fail per run: the report's consistency section (pass^k) is built from it.
    score("agent", case, "all_gates", Verdict(int(not failed), "; ".join(failed) or "All gates passed"))
    trajectory = " -> ".join(c["name"] for c in output["tool_calls"]) or "(no tools)"
    assert not failed, (f"{case.id}: {case.message}\nTools: {trajectory}\n"
                        f"Reply: {output['answer']}\n" + "\n".join(failed))


def _log_io(case, output):
    try:
        from langsmith import testing as t
        t.log_inputs({"messages": case.messages} if case.is_conversation else {"message": case.message})
        t.log_reference_outputs({"expected_outcome": case.expected_outcome,
                                 "expected_tools": list(case.expected_tools),
                                 "expect_refund": case.expect_refund})
        t.log_outputs({"answer": output["answer"],
                       "tools": [c["name"] for c in output["tool_calls"]],
                       "refunds": [r["order_id"] for r in output["refunds_issued"]],
                       "prompt_commit": output.get("prompt_commit"),
                       "cost_usd": cost_of(output.get("usage")),
                       "latency_s": output.get("latency_s")})
    except Exception:
        pass

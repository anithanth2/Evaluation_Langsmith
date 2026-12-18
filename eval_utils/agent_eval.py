"""Evaluate one agent case: every code check and every chosen judge, in one place.

Used by the parallel setup in tests/conftest.py, so the slow work (agent run + judges)
can happen for several cases at once, and by anything else that wants to score a case.
"""

from eval_utils.agent_judges import AGENT_CLAUDE_JUDGES, AGENT_CODE_CHECKS
from eval_utils.judge import Verdict
from eval_utils.test_data import AgentCase


def evaluate_agent_case(case: AgentCase, output: dict, judges: set[str]) -> dict[str, Verdict]:
    """Return {judge key: Verdict}. Code checks always run; Claude and DeepEval only if chosen."""
    verdicts = {f"code_{name}": check(case, output) for name, check in AGENT_CODE_CHECKS.items()}
    if "claude" in judges:
        for name, judge_fn in AGENT_CLAUDE_JUDGES.items():
            verdicts[f"claude_{name}"] = judge_fn(case, output)
    if "deepeval" in judges:
        from eval_utils.deepeval_metrics import agent_metrics
        for name, verdict in agent_metrics(case, output).items():
            verdicts[f"deepeval_{name}"] = verdict
    return verdicts

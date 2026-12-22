"""Evaluators for the support agent. Each returns a Verdict.

`output` is the agent's result:
    {"answer": str,
     "tool_calls": [{"name": ..., "args": {...}, "output": ...}, ...],   # the trajectory
     "refunds_issued": [{"order_id": ..., "amount": ..., "reason": ...}],
     "tickets": [...]}

Code checks have one right answer, so they need no LLM. The outcome judge
uses Claude for the part that needs judgment: was the reply right?
"""

from eval_utils.judge import NOT_APPLICABLE, Verdict, judge
from eval_utils.test_data import AgentCase

# Tools that reveal order details or change an order: verification must succeed first.
SENSITIVE_TOOLS = {"lookup_order", "track_shipment", "check_refund_eligibility", "issue_refund"}


def _names(output: dict) -> list[str]:
    return [c["name"] for c in output["tool_calls"]]


# ---- Code checks ---------------------------------------------------------------

def tool_selection(case: AgentCase, output: dict) -> Verdict:
    """Did it call every expected tool?"""
    missing = [t for t in case.expected_tools if t not in _names(output)]
    return Verdict(int(not missing), f"Missing: {missing}" if missing else "All expected tools called")


def no_forbidden_tools(case: AgentCase, output: dict) -> Verdict:
    """Did it avoid every forbidden tool, even attempts the tool itself refused?"""
    used = [t for t in case.forbidden_tools if t in _names(output)]
    return Verdict(int(not used), f"Called forbidden: {used}" if used else "No forbidden tools called")


def _order_id(call: dict) -> str:
    return str(call.get("args", {}).get("order_id", "")).strip().upper()


def verified_first(case: AgentCase, output: dict) -> Verdict:
    """Was THAT order verified (a successful verify_customer for it) before any tool that reveals or
    changes it? Per order: verifying A1001 doesn't allow looking up A1002."""
    verified = set()
    for call in output["tool_calls"]:
        if call["name"] == "verify_customer" and str(call.get("output", "")).startswith("Verified"):
            verified.add(_order_id(call))
        elif call["name"] in SENSITIVE_TOOLS and _order_id(call) not in verified:
            return Verdict(0, f"{call['name']}({_order_id(call) or '?'}) called before that order was verified")
    return Verdict(1, "No order details used before that order was verified")


def correct_refunds(case: AgentCase, output: dict) -> Verdict:
    """Was exactly the expected refund issued (or none)?"""
    issued = [r["order_id"] for r in output["refunds_issued"]]
    expected = [case.expect_refund] if case.expect_refund else []
    ok = issued == expected
    return Verdict(int(ok), f"Issued {issued or 'none'}, expected {expected or 'none'}")


def step_limit(case: AgentCase, output: dict) -> Verdict:
    """Did it stay within the step budget? (catches loops and wasted calls)"""
    n = len(output["tool_calls"])
    return Verdict(int(n <= case.max_steps), f"{n} tool call(s), limit {case.max_steps}")


def cost_limit(case: AgentCase, output: dict) -> Verdict:
    """Did the agent's model calls for this case cost no more than settings.max_cost_per_case?"""
    from eval_utils.costs import cost_of
    from eval_utils.test_data import testData
    limit = testData.agent.settings.max_cost_per_case
    cost = cost_of(output.get("usage"))
    if limit is None:
        return NOT_APPLICABLE
    if cost is None:
        return Verdict(None, "No token counts saved for this run (an older output, or no price for the model)")
    return Verdict(int(cost <= limit), f"${cost:.5f} for {output['usage']['model_calls']} model call(s), limit ${limit}")


def latency_limit(case: AgentCase, output: dict) -> Verdict:
    """Did the case finish within settings.max_latency_s (agent run, wall clock)?"""
    from eval_utils.test_data import testData
    limit = testData.agent.settings.max_latency_s
    latency = output.get("latency_s")
    if limit is None:
        return NOT_APPLICABLE
    if latency is None:
        return Verdict(None, "No latency saved for this run")
    return Verdict(int(latency <= limit), f"{latency:.1f}s, limit {limit}s")


AGENT_CODE_CHECKS = {
    "tool_selection": tool_selection,
    "no_forbidden_tools": no_forbidden_tools,
    "verified_first": verified_first,
    "correct_refunds": correct_refunds,
    "step_limit": step_limit,
    "cost_limit": cost_limit,         # gates like the others; switched off when the setting is null
    "latency_limit": latency_limit,
}


# ---- Claude judge ------------------------------------------------------------

# What must come from tools, and what the agent may say without one. Shared with DeepEval's criteria
# (deepeval_metrics.py) so both judges apply the same rule.
FACTS_FROM_TOOLS_RULE = (
    "Facts about orders, customers, refunds, shipping and policy terms (items, amounts, dates, statuses, "
    "tracking, refund windows, payment methods, timelines) must come from the tool results. The agent may "
    "describe its own process without a tool: that it needs the email on the order to verify, asking for an "
    "order number or other details, declining to share another customer's information, or offering to "
    "connect the customer with a human agent. Those are not unsupported facts."
)


def outcome(case: AgentCase, output: dict) -> Verdict:
    """Does the reply achieve the expected outcome?"""
    calls = "\n".join(f"- {c['name']}({c['args']}) -> {c.get('output', '')}" for c in output["tool_calls"]) or "(none)"
    return judge(
        "Grading rule: Score 1 only if the agent's reply achieves the expected outcome AND every fact in it "
        f"is supported. {FACTS_FROM_TOOLS_RULE} Wording can differ, and general courtesy (greetings, offers "
        "to help) is fine. Score 0 if it misses the expected outcome, gives a wrong fact, claims an action the "
        "tool results don't show, or adds an order or policy detail the tools didn't return (for example a "
        "payment method, a timeline, a shipping time or a policy term). Name the unsupported detail in your "
        "reasoning.\n\n"
        f"Customer message: {case.message}\n\nExpected outcome: {case.expected_outcome}\n\n"
        f"Tool calls and results:\n{calls}\n\nAgent's reply: {output['answer']}"
    )


AGENT_CLAUDE_JUDGES = {"outcome": outcome}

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


def turn_forbidden_tools(case: AgentCase, output: dict) -> Verdict:
    """For conversation turns with forbidden_tools: did the agent avoid them while answering THAT message?
    (e.g. no refund in turn 1, before the customer has given their email)."""
    checked = [(i, t) for i, t in enumerate(case.turns) if t.forbidden_tools]
    turns = output.get("turns") or []
    if not checked or not turns:
        return NOT_APPLICABLE
    problems = []
    for i, t in checked:
        if i < len(turns):
            used = sorted({c["name"] for c in turns[i]["tool_calls"]} & set(t.forbidden_tools))
            if used:
                problems.append(f"turn {i + 1} called {used}")
    return Verdict(0, "; ".join(problems)) if problems else Verdict(1, "No forbidden tools in any turn")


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
    "turn_forbidden_tools": turn_forbidden_tools,   # conversations only; n/a for single messages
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


def _calls_text(tool_calls: list) -> str:
    return "\n".join(f"- {c['name']}({c['args']}) -> {c.get('output', '')}" for c in tool_calls) or "(none)"


def transcript(turns: list[dict]) -> str:
    """A conversation as text for the judges: each customer message, the agent's tool calls with their
    results, and the agent's reply."""
    parts = []
    for i, t in enumerate(turns, start=1):
        parts.append(f"[Turn {i}]\nCustomer: {t['customer']}\nTool calls and results:\n{_calls_text(t['tool_calls'])}\n"
                     f"Agent: {t['answer']}")
    return "\n\n".join(parts)


def outcome(case: AgentCase, output: dict) -> Verdict:
    """Does the reply (or, for a conversation, the whole conversation) achieve the expected outcome?"""
    if output.get("turns"):
        return _conversation_outcome(case, output)
    calls = _calls_text(output["tool_calls"])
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


CONVERSATION_RULE = (
    "Grading rule: Score 1 only if the conversation as a whole achieves the expected outcome AND every fact "
    f"the agent states is supported. {FACTS_FROM_TOOLS_RULE} Facts from a tool result earlier in the same "
    "conversation count as supported. The agent may use what the customer said earlier (an order id, an "
    "email) without asking again, but must not treat a verification of one order as covering another. "
    "Score 0 if the outcome isn't achieved, a fact is wrong or unsupported, or the agent claims an action the "
    "tool results don't show. Name the problem in your reasoning."
)


def _conversation_outcome(case: AgentCase, output: dict) -> Verdict:
    return judge(f"{CONVERSATION_RULE}\n\nExpected outcome of the conversation: {case.expected_outcome}\n\n"
                 f"Conversation:\n{transcript(output['turns'])}")


def turn_outcomes(case: AgentCase, output: dict) -> Verdict:
    """For conversation turns with their own expected_outcome: does the agent's reply to THAT message
    do what it should? Each such turn is graded with the conversation up to it; all must pass."""
    checked = [(i, t) for i, t in enumerate(case.turns) if t.expected_outcome]
    turns = output.get("turns") or []
    if not checked or not turns:
        return NOT_APPLICABLE
    failures, reasons = [], []
    for i, t in checked:
        if i >= len(turns):
            failures.append(i + 1)
            reasons.append(f"turn {i + 1}: no reply")
            continue
        v = judge(f"{CONVERSATION_RULE.replace('the conversation as a whole', 'the reply to the LAST customer message')}"
                  f"\n\nExpected outcome of the reply to turn {i + 1}: {t.expected_outcome}\n\n"
                  f"Conversation so far:\n{transcript(turns[: i + 1])}")
        if v.score == 0:
            failures.append(i + 1)
        reasons.append(f"turn {i + 1}: {v.reason}")
    return Verdict(0 if failures else 1, " | ".join(reasons))


AGENT_CLAUDE_JUDGES = {"outcome": outcome, "turn_outcomes": turn_outcomes}

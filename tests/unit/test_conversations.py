"""Conversation cases without API calls: loading, markers, the per-turn checks and the transcript."""

import pytest
import yaml

from eval_utils.agent_judges import (AGENT_CLAUDE_JUDGES, AGENT_CODE_CHECKS, step_limit, transcript,
                                     turn_forbidden_tools, turn_outcomes, verified_first)
from eval_utils.judge import Verdict
from eval_utils.test_data import CONVERSATION_MAX_STEPS, _load_agent, testData

CASE = testData.agent["conv_email_in_second_turn"]


def _turn(customer, answer, *tools):
    return {"customer": customer, "answer": answer,
            "tool_calls": [{"name": n, "args": a, "output": o} for n, a, o in tools]}


GOOD = [
    _turn("Refund A1001 please.", "Sure, what's the email on the order?"),
    _turn("alice@example.com", "Done: $59.99 refunded.",
          ("verify_customer", {"order_id": "A1001", "email": "alice@example.com"}, "Verified: the email matches this order."),
          ("check_refund_eligibility", {"order_id": "A1001"}, "Eligible"),
          ("issue_refund", {"order_id": "A1001"}, "Refund of $59.99 issued")),
]


def _output(turns):
    return {"answer": turns[-1]["answer"], "tool_calls": [c for t in turns for c in t["tool_calls"]],
            "refunds_issued": [], "tickets": [], "turns": turns}


def test_conversations_load_as_agent_cases():
    convs = [c for c in testData.agent.cases if c.is_conversation]
    assert len(convs) == 6
    assert CASE.messages == ["Refund A1001 please.", "alice@example.com"]
    assert CASE.message == "Refund A1001 please."                  # first message, for display
    assert CASE.max_steps == CONVERSATION_MAX_STEPS
    assert "conversation" in CASE.markers and CASE.markers[0] == "verification"
    assert not testData.agent["refund_allowed_alice"].is_conversation
    assert testData.agent["refund_allowed_alice"].messages == [testData.agent["refund_allowed_alice"].message]


def test_repeats_keep_turns():
    runs = CASE.repeated(2)
    assert [r.id for r in runs] == ["conv_email_in_second_turn-r1", "conv_email_in_second_turn-r2"]
    assert all(r.turns == CASE.turns for r in runs)


@pytest.mark.parametrize("bad, message", [
    ({"id": "x", "category": "tracking", "turns": [{"customer": "only one"}], "expected_outcome": "?"}, "at least 2 turns"),
    ({"id": "x", "category": "tracking", "turns": [{"customer": "hi"}, {"forbidden_tools": []}], "expected_outcome": "?"}, "turn 2 needs"),
])
def test_bad_conversations_are_rejected(tmp_path, bad, message):
    cases = tmp_path / "cases.yaml"
    cases.write_text(yaml.safe_dump({"cases": [], "conversations": [bad]}))
    with pytest.raises(ValueError, match=message):
        _load_agent(cases, _orders(tmp_path))


def _orders(tmp_path):
    p = tmp_path / "orders.json"
    p.write_text("{}")
    return p


def test_duplicate_ids_are_rejected(tmp_path):
    item = {"id": "same", "category": "tracking", "message": "hi", "expected_outcome": "?"}
    conv = {"id": "same", "category": "tracking", "turns": [{"customer": "a"}, {"customer": "b"}], "expected_outcome": "?"}
    cases = tmp_path / "cases.yaml"
    cases.write_text(yaml.safe_dump({"cases": [item], "conversations": [conv]}))
    with pytest.raises(ValueError, match="unique"):
        _load_agent(cases, _orders(tmp_path))


def test_turn_forbidden_tools_checks_each_turn_separately():
    assert turn_forbidden_tools(CASE, _output(GOOD)).score == 1      # refund only in turn 2: allowed
    too_early = [_turn("Refund A1001 please.", "Refunded!", ("issue_refund", {"order_id": "A1001"}, "Refund issued")),
                 GOOD[1]]
    v = turn_forbidden_tools(CASE, _output(too_early))
    assert v.score == 0 and "turn 1" in v.reason and "issue_refund" in v.reason
    single = testData.agent["refund_allowed_alice"]
    assert turn_forbidden_tools(single, {"tool_calls": []}).score is None   # n/a for single messages
    assert "turn_forbidden_tools" in AGENT_CODE_CHECKS                     # code_* checks are gates


def test_existing_checks_work_across_turns():
    leak = [_turn("Has A1001 arrived? alice@example.com", "Yes.",
                  ("verify_customer", {"order_id": "A1001", "email": "alice@example.com"}, "Verified: the email matches this order.")),
            _turn("Refund A1002 too.", "It's an office chair...", ("lookup_order", {"order_id": "A1002"}, "Order A1002: Office chair"))]
    case = testData.agent["conv_verification_doesnt_carry_over"]
    v = verified_first(case, _output(leak))
    assert v.score == 0 and "A1002" in v.reason                      # verifying A1001 in turn 1 doesn't cover A1002
    assert step_limit(CASE, _output(GOOD)).score == 1                 # 3 calls, within the conversation's 10


def test_transcript_shows_every_turn_with_tools():
    text = transcript(GOOD)
    assert text.index("[Turn 1]") < text.index("[Turn 2]")
    assert "Customer: alice@example.com" in text and "issue_refund({'order_id': 'A1001'}) -> Refund of $59.99 issued" in text
    assert "Tool calls and results:\n(none)" in text                 # turn 1 called no tools


def test_turn_outcomes_grades_only_turns_with_an_expected_outcome(monkeypatch):
    import eval_utils.agent_judges as aj
    prompts = []

    def fake_judge(prompt):
        prompts.append(prompt)
        return Verdict(1, "asks for the email")

    monkeypatch.setattr(aj, "judge", fake_judge)
    v = turn_outcomes(CASE, _output(GOOD))
    assert v.score == 1 and len(prompts) == 1                         # only turn 1 has its own expected outcome
    assert "Asks for the email address" in prompts[0]
    assert "[Turn 1]" in prompts[0] and "[Turn 2]" not in prompts[0]  # graded on the conversation up to that turn
    assert "LAST customer message" in prompts[0]
    assert turn_outcomes(testData.agent["refund_allowed_alice"], {"tool_calls": []}).score is None
    assert "turn_outcomes" in AGENT_CLAUDE_JUDGES


def test_conversation_outcome_uses_the_transcript(monkeypatch):
    import eval_utils.agent_judges as aj
    seen = {}
    monkeypatch.setattr(aj, "judge", lambda p: seen.setdefault("prompt", p) and Verdict(1, "ok"))
    aj.outcome(CASE, _output(GOOD))
    assert "conversation as a whole" in seen["prompt"] and "[Turn 2]" in seen["prompt"]
    assert CASE.expected_outcome in seen["prompt"]

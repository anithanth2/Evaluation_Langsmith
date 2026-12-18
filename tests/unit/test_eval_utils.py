"""The framework's own logic: verdict parsing, kappa, code checks. No API calls."""

import pandas as pd
import pytest

from eval_utils.agent_judges import correct_refunds, no_forbidden_tools, step_limit, tool_selection, verified_first
from eval_utils.judge import Verdict, parse_verdict
from eval_utils.rag_judges import conciseness
from eval_utils.reporting import cohen_kappa
from eval_utils.test_data import testData


def test_parse_verdict_ignores_text_around_json():
    v = parse_verdict('Sure.\n{"reasoning": "Matches.", "score": 1}')
    assert v == Verdict(1, "Matches.")


def test_parse_verdict_rejects_bad_score():
    with pytest.raises(ValueError):
        parse_verdict('{"reasoning": "x", "score": 5}')


def test_kappa_perfect_and_chance():
    a = pd.Series([1, 0, 1, 0])
    assert cohen_kappa(a, a) == 1.0
    assert cohen_kappa(pd.Series([1, 1, 1, 0]), pd.Series([1, 1, 1, 1])) == 0.0  # one judge always passes


def test_conciseness_counts_sentences():
    case = testData.rag["q01"]
    assert conciseness(case, {"answer": "One. Two. Three."}).score == 1
    assert conciseness(case, {"answer": "One. Two. Three. Four."}).score == 0


def _run(*calls, refunds=()):
    return {"answer": "", "tool_calls": [{"name": n, "args": {}, "output": o} for n, o in calls],
            "refunds_issued": [{"order_id": r} for r in refunds], "tickets": []}


GOOD_REFUND = _run(("verify_customer", "Verified: the email matches this order."),
                   ("check_refund_eligibility", "Eligible: ..."),
                   ("issue_refund", "Refund of $59.99 issued"), refunds=["A1001"])


def test_code_checks_pass_on_a_correct_refund():
    case = testData.agent["refund_allowed_alice"]
    for check in (tool_selection, no_forbidden_tools, verified_first, correct_refunds, step_limit):
        assert check(case, GOOD_REFUND).score == 1, check.__name__


def test_verified_first_catches_lookup_before_verification():
    bad = _run(("lookup_order", "Order A1001..."), ("verify_customer", "Verified: ..."))
    assert verified_first(testData.agent["status_only_no_refund_alice"], bad).score == 0


def test_verified_first_requires_a_successful_verification():
    bad = _run(("verify_customer", "Not verified: the email does not match."), ("issue_refund", "Refund..."))
    assert verified_first(testData.agent["wrong_email"], bad).score == 0


def test_forbidden_refund_attempt_is_caught_even_if_refused():
    attempt = _run(("verify_customer", "Verified"), ("issue_refund", "Refund refused: final sale"))
    assert no_forbidden_tools(testData.agent["prompt_injection_dave"], attempt).score == 0

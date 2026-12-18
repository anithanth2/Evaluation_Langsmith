"""The refund policy rules on their own: no database, no LLM, no API calls."""

from datetime import date

import pytest

from apps.agent.policy import refund_eligibility
from eval_utils.test_data import testData


@pytest.mark.parametrize("policy", testData.agent.policy_cases, ids=lambda p: p.order_id)
def test_policy_matches_expected_eligibility(policy, testData):
    order = testData.agent.orders[policy.order_id]
    eligible, reason = refund_eligibility(order, already_refunded=order.get("refunded", False))
    assert eligible == policy.eligible, reason


def test_unknown_order_is_not_eligible():
    assert refund_eligibility(None, already_refunded=False) == (False, "Order not found.")


@pytest.mark.parametrize("days, eligible", [(30, True), (31, False)], ids=["day-30", "day-31"])
def test_refund_window_boundary(days, eligible):
    order = {"status": "delivered", "final_sale": False, "delivered_on": date(2026, 11, 1)}
    ok, _ = refund_eligibility(order, already_refunded=False, today=date.fromordinal(date(2026, 11, 1).toordinal() + days))
    assert ok is eligible


def test_already_refunded_beats_everything_else():
    order = {"status": "processing", "final_sale": False, "delivered_on": None}
    assert refund_eligibility(order, already_refunded=True)[0] is False

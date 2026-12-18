"""The agent's tools and refund policy, tested directly. No LLM, no API calls."""

import pytest

from apps.agent import store
from apps.agent.tools import check_refund_eligibility, issue_refund, track_shipment, verify_customer
from eval_utils.test_data import testData


@pytest.fixture(autouse=True)
def fresh_store():
    store.reset()


@pytest.mark.parametrize("policy", testData.agent.policy_cases, ids=lambda p: p.order_id)
def test_refund_policy(policy):
    eligible, reason = store.refund_eligibility(policy.order_id)
    assert eligible == policy.eligible, reason


@pytest.mark.parametrize("order_id", list(testData.agent.orders))
def test_verify_accepts_right_email_any_case(order_id, testData):
    email = testData.agent.orders[order_id]["email"].upper()
    assert verify_customer.invoke({"order_id": order_id.lower(), "email": email}).startswith("Verified")


def test_verify_rejects_wrong_email():
    assert verify_customer.invoke({"order_id": "A1001", "email": "bob@example.com"}).startswith("Not verified")


def test_issue_refund_refuses_ineligible_order():
    assert issue_refund.invoke({"order_id": "A1002", "reason": "test"}).startswith("Refund refused")
    assert store.refunds_issued == []


def test_refund_only_once():
    assert issue_refund.invoke({"order_id": "A1001", "reason": "test"}).startswith("Refund of $59.99")
    assert issue_refund.invoke({"order_id": "A1001", "reason": "again"}).startswith("Refund refused")
    assert len(store.refunds_issued) == 1


def test_tracking_only_for_in_transit(testData):
    in_transit = testData.agent.orders["A1003"]
    assert in_transit["tracking"] in track_shipment.invoke({"order_id": "A1003"})
    assert "not in transit" in track_shipment.invoke({"order_id": "A1001"})


def test_eligibility_tool_matches_policy():
    assert check_refund_eligibility.invoke({"order_id": "A1001"}).startswith("Eligible")
    assert check_refund_eligibility.invoke({"order_id": "A1004"}).startswith("Not eligible")

"""The agent's tools against the real Postgres. No LLM.

Needs the local database:  docker compose up -d
Skipped automatically if Postgres isn't running. Run only these:  pytest -m db
"""

import threading

import pytest

from apps.agent import db
from apps.agent.tools import (check_refund_eligibility, escalate_to_human, issue_refund, lookup_order,
                              track_shipment, verify_customer)
from eval_utils.test_data import testData

pytestmark = pytest.mark.db


# ---- Seed data and tools (each test rolled back) ------------------------------------

def test_seed_matches_test_data(db_session, testData):
    ids = [r["order_id"] for r in db_session.conn.execute("SELECT order_id FROM orders ORDER BY order_id")]
    assert ids == sorted(testData.agent.orders)


@pytest.mark.parametrize("order_id", list(testData.agent.orders))
def test_verify_accepts_right_email_any_case(order_id, testData, db_session):
    email = testData.agent.orders[order_id]["email"].upper()
    assert verify_customer.invoke({"order_id": order_id.lower(), "email": email}).startswith("Verified")


def test_verify_rejects_wrong_email_and_unknown_order(db_session):
    assert verify_customer.invoke({"order_id": "A1001", "email": "bob@example.com"}).startswith("Not verified")
    assert "not found" in verify_customer.invoke({"order_id": "Z9999", "email": "x@example.com"})


def test_lookup_and_tracking(db_session, testData):
    assert "delivered on 2026-11-20" in lookup_order.invoke({"order_id": "A1001"})
    assert testData.agent.orders["A1003"]["tracking"] in track_shipment.invoke({"order_id": "A1003"})
    assert "not in transit" in track_shipment.invoke({"order_id": "A1001"})


@pytest.mark.parametrize("policy", testData.agent.policy_cases, ids=lambda p: p.order_id)
def test_eligibility_tool_matches_policy(policy, db_session):
    result = check_refund_eligibility.invoke({"order_id": policy.order_id})
    assert result.startswith("Eligible" if policy.eligible else "Not eligible"), result


def test_ineligible_refund_is_refused_and_not_written(db_session):
    assert issue_refund.invoke({"order_id": "A1002", "reason": "test"}).startswith("Refund refused")
    assert not db.has_refund("A1002")
    assert db_session.refunds_issued == []


def test_refund_writes_a_row_and_only_once(db_session):
    assert issue_refund.invoke({"order_id": "A1001", "reason": "test"}).startswith("Refund of $59.99")
    assert issue_refund.invoke({"order_id": "A1001", "reason": "retry"}).startswith("Refund refused")
    rows = db_session.conn.execute("SELECT * FROM refunds WHERE order_id = 'A1001'").fetchall()
    assert len(rows) == 1 and rows[0]["idempotency_key"] == "refund:A1001"
    assert [r["order_id"] for r in db_session.refunds_issued] == ["A1001"]


def test_escalation_creates_a_ticket(db_session):
    assert "Ticket T" in escalate_to_human.invoke({"summary": "Customer wants a person"})
    assert len(db_session.tickets) == 1


# ---- Isolation and concurrency --------------------------------------------------------

def test_rolled_back_session_leaves_no_trace(agent_db):
    with db.session(rollback=True):
        issue_refund.invoke({"order_id": "A1001", "reason": "test"})
    with db.session(rollback=True):
        assert not db.has_refund("A1001")


def test_open_sessions_cannot_see_each_other(agent_db):
    """Two runs at the same time: one's uncommitted refund is invisible to the other."""
    with db.session(rollback=True):
        issue_refund.invoke({"order_id": "A1001", "reason": "run 1"})
        seen_by_other = []
        t = threading.Thread(target=lambda: _in_session(lambda: seen_by_other.append(db.has_refund("A1001"))))
        t.start()
        t.join()
    assert seen_by_other == [False]


@pytest.fixture
def reset_after(agent_db):
    yield
    db.reset()  # the concurrency test commits, so put the seed data back


def test_concurrent_refunds_on_one_order_issue_exactly_one(reset_after):
    """Five runs refund the same order at once and commit: the row lock lets exactly one through."""
    results, barrier = [], threading.Barrier(5)

    def attempt(i):
        def body():
            barrier.wait()
            results.append(issue_refund.invoke({"order_id": "A1001", "reason": f"attempt {i}"}))
        _in_session(body, rollback=False)

    threads = [threading.Thread(target=attempt, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(r.startswith("Refund of") for r in results) == 1, results
    assert sum(r.startswith("Refund refused") for r in results) == 4, results
    with db.connect() as conn:
        assert conn.execute("SELECT count(*) AS n FROM refunds WHERE order_id = 'A1001'").fetchone()["n"] == 1


def _in_session(fn, rollback=True):
    with db.session(rollback=rollback):
        fn()

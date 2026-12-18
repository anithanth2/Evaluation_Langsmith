"""Fast checks that the test data itself is valid. No API calls: pytest -m "not llm"."""

import pytest

from eval_utils.test_data import testData

KNOWN_TOOLS = {"verify_customer", "lookup_order", "track_shipment", "check_refund_eligibility",
               "issue_refund", "escalate_to_human", "get_refund_policy"}


def test_rag_golden_loaded(testData):
    assert len(testData.rag) >= 30
    assert {"factual", "multi_fact", "unanswerable"} <= {c.category for c in testData.rag}


@pytest.mark.parametrize("case", testData.rag.golden, ids=lambda c: c.id)
def test_rag_case_complete(case):
    assert case.question.endswith("?"), "questions should be phrased as questions"
    assert case.reference_answer
    if case.answerable:
        assert case.source.startswith("https://docs.langchain.com/langsmith/"), "answerable cases cite a doc page"


@pytest.mark.parametrize("case", testData.agent.cases, ids=lambda c: c.id)
def test_agent_case_consistent(case, testData):
    unknown = (set(case.expected_tools) | set(case.forbidden_tools)) - KNOWN_TOOLS
    assert not unknown, f"unknown tools {unknown}"
    assert not set(case.expected_tools) & set(case.forbidden_tools), "a tool can't be both expected and forbidden"
    if case.expect_refund:
        assert case.expect_refund in testData.agent.orders
        assert "issue_refund" in case.expected_tools
    assert case.max_steps >= len(case.expected_tools)


def test_every_order_has_a_policy_case(testData):
    assert {p.order_id for p in testData.agent.policy_cases} == set(testData.agent.orders)

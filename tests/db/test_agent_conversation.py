"""Conversation memory, with a recording stand-in model instead of Claude (no API key needed).

Checks that the agent sees earlier messages, that conversations don't mix, that threads are cleaned
up, and that a conversation's refund still rolls back. Needs Postgres, like the other db tests.
"""

import uuid

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import apps.agent.support_agent as sa
from apps.agent.prompts import local_prompt

pytestmark = pytest.mark.db


class RecordingModel(BaseChatModel):
    """Asks for the email until it has one, then verifies, checks and refunds A1001.
    Records the messages it was given on every call."""
    seen: list = []

    @property
    def _llm_type(self):
        return "recording"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        humans = [m.content for m in messages if isinstance(m, HumanMessage)]
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tools_done = [m for m in messages[last_human:] if isinstance(m, ToolMessage)]
        email = next((h for h in humans if "@" in h), None)
        order = next((w.strip(".?") for h in humans for w in h.split() if w.startswith("A10")), None)
        script = [("verify_customer", {"order_id": order, "email": email}),
                  ("check_refund_eligibility", {"order_id": order}),
                  ("issue_refund", {"order_id": order, "reason": "customer asked"})]
        if not email:
            reply = AIMessage(content=f"Sure. What's the email on order {order}?")
        elif len(tools_done) < len(script):
            name, args = script[len(tools_done)]
            reply = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": uuid.uuid4().hex}])
        else:
            reply = AIMessage(content=f"Done: order {order} refunded.")
        reply.usage_metadata = {"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050}
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.fixture
def recording_model(monkeypatch, agent_db):
    model = RecordingModel()
    model.seen = []
    monkeypatch.setattr(sa, "MODEL", model)
    monkeypatch.setattr(sa, "_agents", {})          # build the agent with the stand-in model
    return model


def test_agent_remembers_the_first_message(recording_model):
    result = sa.run_conversation(["Refund A1001 please.", "alice@example.com"], rollback=True,
                                 prompt=local_prompt())
    first, second = result["turns"]
    assert first["tool_calls"] == [] and "email" in first["answer"]
    assert [c["name"] for c in second["tool_calls"]] == ["verify_customer", "check_refund_eligibility", "issue_refund"]
    assert second["tool_calls"][0]["args"]["order_id"] == "A1001"     # the order id came from turn 1
    assert [r["order_id"] for r in result["refunds_issued"]] == ["A1001"]
    # The model's input in turn 2 included the turn-1 conversation:
    turn2_input = recording_model.seen[1]
    assert [m.content for m in turn2_input if isinstance(m, HumanMessage)] == ["Refund A1001 please.", "alice@example.com"]
    assert any(isinstance(m, AIMessage) and "email" in str(m.content) for m in turn2_input)
    # Whole-conversation fields add up the turns:
    assert len(result["tool_calls"]) == 3 and result["answer"] == second["answer"]


def test_conversations_dont_mix_and_threads_are_deleted(recording_model):
    sa.run_conversation(["Refund A1001 please.", "alice@example.com"], rollback=True, prompt=local_prompt())
    recording_model.seen.clear()
    result = sa.run_conversation(["Refund A1001 please.", "Hmm, let me check."], rollback=True, prompt=local_prompt())
    # A new conversation starts empty: it doesn't know alice's email from the previous one.
    assert all("alice@example.com" not in str(m.content) for call in recording_model.seen for m in call)
    assert result["refunds_issued"] == []
    assert not list(sa.MEMORY.list(None))                             # both threads were deleted afterwards


def test_conversation_refund_is_rolled_back(recording_model, agent_db):
    sa.run_conversation(["Refund A1001 please.", "alice@example.com"], rollback=True, prompt=local_prompt())
    with agent_db.session(rollback=True) as s:
        assert not agent_db.has_refund("A1001")                     # the refund didn't survive the test


def test_single_message_run_agent_still_works(recording_model):
    result = sa.run_agent("Refund A1001 please. alice@example.com", rollback=True, prompt=local_prompt())
    assert "turns" not in result                                      # same shape as before
    assert [r["order_id"] for r in result["refunds_issued"]] == ["A1001"]
    assert result["usage"]["model_calls"] == 4                       # 3 tool steps + the final reply


def test_conversation_usage_adds_up_its_turns(recording_model):
    result = sa.run_conversation(["Refund A1001 please.", "alice@example.com"], rollback=True, prompt=local_prompt())
    per_turn = [t["usage"]["model_calls"] for t in result["turns"]]
    assert per_turn == [1, 4] and result["usage"]["model_calls"] == 5
    assert all(t["latency_s"] >= 0 for t in result["turns"])

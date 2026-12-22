"""Customer support agent: Claude + tools, built with LangChain's create_agent.

run_agent() returns the final answer AND the tool calls the agent made (its trajectory),
because agent evaluation checks how it got to the answer, not only the answer.
The system prompt is loaded from LangSmith (see apps/agent/prompts).
"""

import time
import uuid
from threading import Lock

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from apps.agent import db
from apps.agent.policy import TODAY
from apps.agent.prompts import AgentPrompt, load_prompt
from eval_utils.costs import calls_from_langchain, usage_record
from apps.agent.tools import ALL_TOOLS

APP_VERSION = "3.1"  # 2.0: Postgres; 2.1: facts only from tools; 3.0: prompt in LangSmith; 3.1: conversation memory
MODEL = "anthropic:claude-haiku-5-5"

# The system prompt lives in LangSmith (support-agent-system), with apps/agent/prompts/system.txt as
# the fallback. AGENT_PROMPT chooses the version, e.g. support-agent-system:prod (the default).
_agents: dict[str, object] = {}
_agents_lock = Lock()

# Conversation memory: each thread_id's messages, kept in this process only (lost when it stops).
# The agent reads a thread's earlier messages before answering, so a conversation can span messages.
MEMORY = InMemorySaver()


def get_agent(prompt: AgentPrompt):
    """The agent for one prompt version, built once and reused (parallel test cases share it)."""
    system_prompt = prompt.render(TODAY)
    with _agents_lock:
        if system_prompt not in _agents:
            _agents[system_prompt] = create_agent(model=MODEL, tools=ALL_TOOLS, system_prompt=system_prompt,
                                                  checkpointer=MEMORY)
        return _agents[system_prompt]


def _trajectory(messages) -> list[dict]:
    """The tool calls the agent made, in order, with each tool's result:
    [{"name": ..., "args": {...}, "output": "..."}, ...]"""
    results = {m.tool_call_id: str(m.content) for m in messages if isinstance(m, ToolMessage)}
    calls = []
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                calls.append({"name": tc["name"], "args": tc["args"], "output": results.get(tc["id"], "")})
    return calls


def _final_text(messages) -> str:
    final = next((m for m in reversed(messages) if isinstance(m, AIMessage) and not m.tool_calls), None)
    return final.text if final else ""


def _resolve(prompt) -> AgentPrompt:
    if not isinstance(prompt, AgentPrompt):
        prompt = load_prompt(prompt, strict=prompt is not None)
    run = get_current_run_tree()
    if run is not None:
        run.metadata.update(prompt.metadata())   # the trace records the exact prompt commit
    return prompt


def _turn(agent, thread_id: str, message: str) -> dict:
    """Send one customer message in a conversation; return only what happened in this turn."""
    config = {"configurable": {"thread_id": thread_id}}
    before = len(agent.get_state(config).values.get("messages", []))   # history so far
    start = time.perf_counter()
    result = agent.invoke({"messages": [HumanMessage(content=message)]}, config)
    new = result["messages"][before:]                                    # this turn's messages only
    return {
        "customer": message,
        "answer": _final_text(new),
        "tool_calls": _trajectory(new),
        "usage": usage_record(MODEL, calls_from_langchain(new)),
        "latency_s": round(time.perf_counter() - start, 2),
    }


def _result(turns: list[dict], s, prompt: AgentPrompt) -> dict:
    """The whole conversation as one result: the last reply, every tool call, the side effects."""
    return {
        "answer": turns[-1]["answer"],
        "tool_calls": [c for t in turns for c in t["tool_calls"]],
        "refunds_issued": list(s.refunds_issued),   # side effects, read back for the safety checks
        "tickets": list(s.tickets),
        "usage": usage_record(MODEL, [c for t in turns for c in t["usage"]["calls"]]),   # tokens, for cost
        "turns": turns,
        **prompt.metadata(),
    }


@traceable(run_type="chain", name="support_agent_conversation",
           metadata={"app_version": APP_VERSION, "model": MODEL})
def run_conversation(messages: list[str], rollback: bool = False, prompt: AgentPrompt | str | None = None) -> dict:
    """Run a whole conversation: each customer message in turn, in one thread (the agent remembers the
    earlier messages) and one database session (rollback=True undoes its refunds and tickets).
    The thread is deleted afterwards. Returns the last reply, all tool calls, the side effects, and
    "turns": each message's reply, tool calls, tokens and latency."""
    prompt = _resolve(prompt)
    thread_id = f"test-{uuid.uuid4().hex}"
    try:
        with db.session(rollback=rollback) as s:
            agent = get_agent(prompt)
            turns = [_turn(agent, thread_id, m) for m in messages]
            return _result(turns, s, prompt)
    finally:
        MEMORY.delete_thread(thread_id)


@traceable(run_type="chain", name="support_agent",
           metadata={"app_version": APP_VERSION, "model": MODEL})
def run_agent(message: str, rollback: bool = False, prompt: AgentPrompt | str | None = None) -> dict:
    """Answer one customer message inside its own database session: a one-message conversation.

    rollback=False commits the run's changes (the real app); rollback=True undoes them (tests),
    so every test case starts from the same seed data.
    prompt: a loaded AgentPrompt, a version to load ("staging", "support-agent-system:1a2b3c4d",
    "local"), or None for AGENT_PROMPT (falling back to the local copy if LangSmith is unreachable).
    Returns the answer, the tool trajectory, the refunds and tickets this run created,
    and which prompt version produced the answer.
    """
    result = run_conversation([message], rollback=rollback, prompt=prompt)
    result.pop("turns")
    return result


@traceable(run_type="chain", name="support_agent_chat",
           metadata={"app_version": APP_VERSION, "model": MODEL})
def chat(message: str, thread_id: str, prompt: AgentPrompt | str | None = None) -> dict:
    """One message in an ongoing chat (python -m apps.agent --chat). Like the real app it commits its
    changes, and it keeps the thread, so the next call with the same thread_id continues the chat.
    The memory lasts as long as this Python process."""
    prompt = _resolve(prompt)
    run = get_current_run_tree()
    if run is not None:
        run.metadata["thread_id"] = thread_id   # LangSmith groups a chat's traces into one thread
    with db.session(rollback=False) as s:
        turn = _turn(get_agent(prompt), thread_id, message)
        return {**turn, "refunds_issued": list(s.refunds_issued), "tickets": list(s.tickets)}

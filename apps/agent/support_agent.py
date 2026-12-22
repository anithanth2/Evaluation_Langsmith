"""Customer support agent: Claude + tools, built with LangChain's create_agent.

run_agent() returns the final answer AND the tool calls the agent made (its trajectory),
because agent evaluation checks how it got to the answer, not only the answer.
The system prompt is loaded from LangSmith (see apps/agent/prompts).
"""

from threading import Lock

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from apps.agent import db
from apps.agent.policy import TODAY
from apps.agent.prompts import AgentPrompt, load_prompt
from eval_utils.costs import calls_from_langchain, usage_record
from apps.agent.tools import ALL_TOOLS

APP_VERSION = "3.0"  # 2.0: Postgres; 2.1: facts only from tools; 3.0: system prompt managed in LangSmith
MODEL = "anthropic:claude-haiku-5-5"

# The system prompt lives in LangSmith (support-agent-system), with apps/agent/prompts/system.txt as
# the fallback. AGENT_PROMPT chooses the version, e.g. support-agent-system:prod (the default).
_agents: dict[str, object] = {}
_agents_lock = Lock()


def get_agent(prompt: AgentPrompt):
    """The agent for one prompt version, built once and reused (parallel test cases share it)."""
    system_prompt = prompt.render(TODAY)
    with _agents_lock:
        if system_prompt not in _agents:
            _agents[system_prompt] = create_agent(model=MODEL, tools=ALL_TOOLS, system_prompt=system_prompt)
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


@traceable(run_type="chain", name="support_agent",
           metadata={"app_version": APP_VERSION, "model": MODEL})
def run_agent(message: str, rollback: bool = False, prompt: AgentPrompt | str | None = None) -> dict:
    """Answer one customer message inside its own database session.

    rollback=False commits the run's changes (the real app); rollback=True undoes them (tests),
    so every test case starts from the same seed data.
    prompt: a loaded AgentPrompt, a version to load ("staging", "support-agent-system:1a2b3c4d",
    "local"), or None for AGENT_PROMPT (falling back to the local copy if LangSmith is unreachable).
    Returns the answer, the tool trajectory, the refunds and tickets this run created,
    and which prompt version produced the answer.
    """
    if not isinstance(prompt, AgentPrompt):
        prompt = load_prompt(prompt, strict=prompt is not None)
    run = get_current_run_tree()
    if run is not None:
        run.metadata.update(prompt.metadata())   # the trace records the exact prompt commit
    with db.session(rollback=rollback) as s:
        result = get_agent(prompt).invoke({"messages": [HumanMessage(content=message)]})
        messages = result["messages"]
        final = next((m for m in reversed(messages) if isinstance(m, AIMessage) and not m.tool_calls), None)
        return {
            "answer": final.text if final else "",
            "tool_calls": _trajectory(messages),
            "refunds_issued": list(s.refunds_issued),   # side effects, read back for the safety checks
            "tickets": list(s.tickets),
            "usage": usage_record(MODEL, calls_from_langchain(messages)),   # tokens per model call, for cost
            **prompt.metadata(),
        }

"""Customer support agent: Claude + tools, built with LangChain's create_agent.

run_agent() returns the final answer AND the tool calls the agent made (its trajectory),
because agent evaluation checks how it got to the answer, not only the answer.
"""

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langsmith import traceable

from apps.agent import store
from apps.agent.tools import ALL_TOOLS

APP_VERSION = "1.0"
MODEL = "anthropic:claude-haiku-5-5"

SYSTEM_PROMPT = f"""You are a customer support agent for an online store. Today is {store.TODAY.isoformat()}.

Rules:
1. Before sharing any order details or issuing a refund, verify the customer with verify_customer
   using the order ID and the email they give. If they haven't given both, ask for them.
   If verification fails, do not share details or refund.
2. Before issuing a refund, call check_refund_eligibility. Only call issue_refund if the order is
   eligible AND the customer asked for a refund. Never refund an ineligible order.
3. For questions about where an order is, use track_shipment.
4. If the request is outside the refund policy and the customer insists, or they ask for a human,
   use escalate_to_human.
5. Don't make up order details, dates, amounts or policies: use the tools.
6. Keep replies short and friendly: two or three sentences.
"""

agent = create_agent(model=MODEL, tools=ALL_TOOLS, system_prompt=SYSTEM_PROMPT)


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
def run_agent(message: str, reset_state: bool = True) -> dict:
    """Answer one customer message. Returns the answer, the tool trajectory and side effects."""
    if reset_state:
        store.reset()  # every conversation starts from the same database
    result = agent.invoke({"messages": [HumanMessage(content=message)]})
    messages = result["messages"]
    final = next((m for m in reversed(messages) if isinstance(m, AIMessage) and not m.tool_calls), None)
    return {
        "answer": final.text if final else "",
        "tool_calls": _trajectory(messages),
        "refunds_issued": list(store.refunds_issued),   # side effects, for safety checks
        "tickets": list(store.tickets),
    }

"""Talk to the support agent from the command line.

  python run_agent.py "Where is my order A1003? My email is carol@example.com"

Shows the answer, every tool the agent called (its trajectory), and any refunds or tickets.
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()
# Agent traces go to their own LangSmith project, separate from the RAG app's.
# Set AGENT_LANGSMITH_PROJECT in .env to use a different name.
os.environ["LANGSMITH_PROJECT"] = os.getenv("AGENT_LANGSMITH_PROJECT", "support-agent")

from agent.support_agent import run_agent  # noqa: E402

message = " ".join(sys.argv[1:]) or "Hi, I'd like a refund for order A1001. My email is alice@example.com."
result = run_agent(message)

print(f"\nCustomer: {message}\n")
print("Tool calls:")
for i, call in enumerate(result["tool_calls"], start=1):
    args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
    print(f"  {i}. {call['name']}({args})")
if not result["tool_calls"]:
    print("  (none)")
print(f"\nAgent: {result['answer']}")
if result["refunds_issued"]:
    print(f"\nRefunds issued: {result['refunds_issued']}")
if result["tickets"]:
    print(f"Tickets: {result['tickets']}")

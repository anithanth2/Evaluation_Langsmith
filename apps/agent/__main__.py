"""Talk to the support agent:  python -m apps.agent "Where is my order A1003? carol@example.com"

Shows every tool the agent called (its trajectory), its reply, and any refunds or tickets.
Like the real app, it COMMITS its changes: a refund here stays in the database.
Put the seed data back with:  python -m apps.agent.db reset
The prompt version comes from AGENT_PROMPT (default support-agent-system:prod), e.g.
    AGENT_PROMPT=staging python -m apps.agent "..."
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()
# Agent traces go to their own LangSmith project, separate from the RAG app's.
os.environ["LANGSMITH_PROJECT"] = os.getenv("AGENT_LANGSMITH_PROJECT", "support-agent")

from apps.agent import db  # noqa: E402

if not db.is_available():
    sys.exit(f"Can't reach Postgres at {db.DATABASE_URL}.\n"
             "Start it with:  docker compose up -d   then:  python -m apps.agent.db reset")

from apps.agent.support_agent import run_agent  # noqa: E402

message = " ".join(sys.argv[1:]) or "Hi, I'd like a refund for order A1001. My email is alice@example.com."
result = run_agent(message)

print(f"\nPrompt: {result['prompt_source']} ({result['prompt_commit'] or 'apps/agent/prompts/system.txt'})")
print(f"\nCustomer: {message}\n\nTool calls:")
for i, call in enumerate(result["tool_calls"], start=1):
    args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
    print(f"  {i}. {call['name']}({args})\n     -> {call['output']}")
if not result["tool_calls"]:
    print("  (none)")
print(f"\nAgent: {result['answer']}")
if result["refunds_issued"]:
    print(f"\nRefunds issued: {result['refunds_issued']}")
if result["tickets"]:
    print(f"Tickets: {result['tickets']}")

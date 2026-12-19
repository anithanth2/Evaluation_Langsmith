"""The support agent's system prompt, managed in LangSmith, with a local copy as a fallback.

The prompt lives in LangSmith as `support-agent-system`. Every save there is a new commit,
and tags such as `prod` and `staging` point at commits. The agent loads the version that
AGENT_PROMPT names (default: support-agent-system:prod).

    prompt = load_prompt()                       # AGENT_PROMPT, falling back to system.txt
    prompt = load_prompt("staging")              # a tag (short form of support-agent-system:staging)
    prompt = load_prompt("support-agent-system:1a2b3c4d")   # one exact commit
    prompt = load_prompt("local")                # system.txt only, no LangSmith call
    prompt.render(today)                         # the system prompt text for the agent
    prompt.version                               # e.g. "support-agent-system@1a2b3c4d"

strict=False (the app's default): if LangSmith can't be reached, or the prompt isn't there,
use system.txt and log a warning, so the agent keeps working. strict=True (tests that name a
version): raise instead, so an evaluation never quietly tests a different prompt.

The prompt has one variable, {today}. Any other {...} in the text would be read as a variable,
so write literal braces as {{ and }}.

Command line: python -m apps.agent.prompts push | show | pull   (see __main__.py)
"""

import logging
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate

PROMPT_NAME = "support-agent-system"
DEFAULT_TAG = "prod"
LOCAL_FILE = Path(__file__).with_name("system.txt")
ALLOWED_VARIABLES = {"today"}

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentPrompt:
    template: ChatPromptTemplate = field(repr=False)
    ref: str                  # what was asked for, e.g. "support-agent-system:prod"
    commit: str | None        # the LangSmith commit actually used; None for the local file
    source: str               # "langsmith" or "local"

    @property
    def version(self) -> str:
        return f"{PROMPT_NAME}@{self.commit[:8]}" if self.commit else "local file (apps/agent/prompts/system.txt)"

    @property
    def pinned_ref(self) -> str:
        """A reference to exactly this version, which a later tag move can't change."""
        return f"{PROMPT_NAME}:{self.commit}" if self.commit else "local"

    def metadata(self) -> dict:
        """For traces and saved outputs: which prompt produced an answer."""
        return {"prompt_ref": self.ref, "prompt_commit": self.commit, "prompt_source": self.source}

    def text(self) -> str:
        """The raw template, with {today} still in it."""
        return self.template.messages[0].prompt.template

    def render(self, today: date) -> str:
        values = {"today": today.isoformat()}
        messages = self.template.format_messages(**{k: values[k] for k in self.template.input_variables})
        return "\n\n".join(str(m.content) for m in messages)


def default_ref() -> str:
    return os.getenv("AGENT_PROMPT") or f"{PROMPT_NAME}:{DEFAULT_TAG}"


def normalize_ref(ref: str) -> str:
    """'staging' -> 'support-agent-system:staging'; a full name or 'local' is unchanged."""
    if ref == "local" or ":" in ref or "/" in ref or ref == PROMPT_NAME:
        return ref
    return f"{PROMPT_NAME}:{ref}"


def local_template() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", LOCAL_FILE.read_text(encoding="utf-8"))])


def local_prompt(ref: str = "local") -> AgentPrompt:
    return _checked(AgentPrompt(local_template(), ref=ref, commit=None, source="local"))


def load_prompt(ref: str | None = None, *, strict: bool = False, skip_cache: bool = False,
                client=None) -> AgentPrompt:
    """Load the prompt version `ref` names (default: AGENT_PROMPT, else support-agent-system:prod)."""
    ref = normalize_ref(ref or default_ref())
    if ref == "local":
        return local_prompt()
    try:
        if client is None:
            from langsmith import Client
            client = Client()
        template = client.pull_prompt(ref, skip_cache=skip_cache)
        commit = (template.metadata or {}).get("lc_hub_commit_hash")
        return _checked(AgentPrompt(template, ref=ref, commit=commit, source="langsmith"))
    except Exception as e:
        if strict:
            raise RuntimeError(f"Could not load prompt {ref!r} from LangSmith: {e}") from e
        log.warning("Could not load prompt %r from LangSmith (%s); using the local copy %s",
                    ref, e, LOCAL_FILE)
        return local_prompt(ref)


def _checked(prompt: AgentPrompt) -> AgentPrompt:
    """Catch edits that would break the agent: not a chat prompt, or an unknown {variable}."""
    t = prompt.template
    if not isinstance(t, ChatPromptTemplate) or not t.messages:
        raise ValueError(f"{prompt.ref}: expected a chat prompt with a system message, got {type(t).__name__}")
    unknown = set(t.input_variables) - ALLOWED_VARIABLES
    if unknown:
        raise ValueError(f"{prompt.ref}: unknown variables {sorted(unknown)}. The prompt may only use "
                         f"{sorted(ALLOWED_VARIABLES)}; write literal braces as {{{{ and }}}}.")
    return prompt

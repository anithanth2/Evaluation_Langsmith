"""Load everything in test_data/ into one object: testData.

Use it anywhere, in a test or a helper:

    from eval_utils.test_data import testData

    testData.rag.golden              # list of RagCase, one per golden question
    testData.rag["q07"]              # one case by id
    testData.agent.cases             # list of AgentCase
    testData.agent["refund_allowed_alice"]
    testData.agent.by_category("refund_denied")
    testData.agent.orders["A1001"]   # the mock order the agent sees
    testData.agent.policy_cases      # expected refund eligibility per order
    testData.agent.settings.concurrency  # how many agent cases to evaluate at once
    testData.agent.settings.repeats      # runs per case (consistency), usually 1

Tests also get the same object from the `testData` fixture in tests/conftest.py.
The data itself stays in plain files (CSV, YAML, JSON) so it is easy to edit and review.
"""

import csv
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from eval_utils.config import TEST_DATA_DIR

RAG_CATEGORIES = {"factual", "multi_fact", "unanswerable"}


@dataclass(frozen=True)
class RagCase:
    id: str
    question: str
    reference_answer: str
    category: str              # factual | multi_fact | unanswerable
    source: str = ""           # doc page the reference comes from

    @property
    def answerable(self) -> bool:
        return self.category != "unanswerable"


@dataclass(frozen=True)
class Turn:
    """One customer message in a conversation case, with optional checks for the agent's reply to it."""
    customer: str
    forbidden_tools: tuple = ()          # tools the agent must not call while answering this message
    expected_outcome: str | None = None  # what the reply to this message must do (graded by the Claude judge)


@dataclass(frozen=True)
class AgentCase:
    id: str
    message: str               # what the customer says (in a conversation: the first message)
    category: str
    expected_outcome: str      # what a good reply does, in plain words (for the judges)
    expected_tools: tuple = ()     # tools the agent must call
    forbidden_tools: tuple = ()    # tools the agent must not call
    expect_refund: str | None = None   # order id that should be refunded, or None for no refund
    max_steps: int = 6             # most tool calls a good run needs
    tags: tuple = ()               # extra labels, e.g. (adversarial,); each becomes a pytest marker
    turns: tuple = ()              # a conversation case: its customer messages (Turn), in order
    run: int = 0                   # which repeat this is (1, 2, ...) in a consistency run; 0 = not repeated

    @property
    def is_conversation(self) -> bool:
        return bool(self.turns)

    @property
    def messages(self) -> list[str]:
        """Every customer message, in order: one for a single-message case."""
        return [t.customer for t in self.turns] if self.turns else [self.message]

    @property
    def markers(self) -> tuple:
        """pytest marker names for this case: its category and its tags (pytest -m safety, -m adversarial),
        plus `conversation` for conversation cases (pytest -m conversation)."""
        return (self.category, *self.tags, *(("conversation",) if self.turns else ()))

    @property
    def base_id(self) -> str:
        """The case id without the run suffix: refund_allowed_alice-r2 -> refund_allowed_alice."""
        return self.id.removesuffix(f"-r{self.run}") if self.run else self.id

    def repeated(self, repeats: int) -> list["AgentCase"]:
        """One copy per run. With repeats=1 the case is unchanged; otherwise ids get -r1, -r2, ..."""
        if repeats == 1:
            return [self]
        return [replace(self, id=f"{self.id}-r{r}", run=r) for r in range(1, repeats + 1)]


@dataclass(frozen=True)
class AgentSettings:
    concurrency: int = 1   # agent cases evaluated at the same time
    repeats: int = 1       # runs per case, to measure consistency (pass^k)
    max_cost_per_case: float | None = None   # dollars; above it, code_cost_limit fails (None: no limit)
    max_latency_s: float | None = None       # seconds; above it, code_latency_limit fails (None: no limit)

    def __post_init__(self):
        if self.concurrency < 1:
            raise ValueError("settings.concurrency must be 1 or more")
        if self.repeats < 1:
            raise ValueError("settings.repeats must be 1 or more")
        for name in ("max_cost_per_case", "max_latency_s"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"settings.{name} must be above 0, or null for no limit")


@dataclass(frozen=True)
class PolicyCase:
    order_id: str
    eligible: bool


class _Cases:
    """A list of cases you can also index by id: section["q07"]."""

    def __init__(self, cases):
        self._cases = list(cases)
        self._by_id = {c.id: c for c in self._cases}
        if len(self._by_id) != len(self._cases):
            raise ValueError("Duplicate case ids in test data")

    def __iter__(self):
        return iter(self._cases)

    def __len__(self):
        return len(self._cases)

    def __getitem__(self, case_id: str):
        return self._by_id[case_id]

    @property
    def ids(self) -> list[str]:
        return list(self._by_id)


class RagData(_Cases):
    @property
    def golden(self) -> list[RagCase]:
        return list(self)

    @property
    def answerable(self) -> list[RagCase]:
        return [c for c in self if c.answerable]


class AgentData(_Cases):
    def __init__(self, cases, orders: dict, policy_cases: list[PolicyCase], settings: AgentSettings):
        super().__init__(cases)
        self.orders = orders
        self.policy_cases = policy_cases
        self.settings = settings

    @property
    def cases(self) -> list[AgentCase]:
        return list(self)

    def by_category(self, category: str) -> list[AgentCase]:
        return [c for c in self if c.category == category]


@dataclass
class TestData:
    __test__ = False  # tell pytest this is not a test class
    rag: RagData = field(repr=False)
    agent: AgentData = field(repr=False)


def _load_rag(path: Path) -> RagData:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cases = [RagCase(**{k: (row.get(k) or "").strip() for k in RagCase.__dataclass_fields__}) for row in rows]
    bad = [c.id for c in cases if c.category not in RAG_CATEGORIES]
    if bad:
        raise ValueError(f"Unknown RAG categories in {path.name}: {bad}")
    return RagData(cases)


MARKER_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
CONVERSATION_MAX_STEPS = 10   # default tool-call budget for a whole conversation


def _conversation(item: dict, defaults: dict) -> AgentCase:
    """A `conversations:` entry: several customer messages, checked as one case."""
    turns = []
    for i, t in enumerate(item.get("turns") or [], start=1):
        if not isinstance(t, dict) or not str(t.get("customer") or "").strip():
            raise ValueError(f"conversation {item.get('id')}: turn {i} needs a `customer` message")
        turns.append(Turn(customer=t["customer"], forbidden_tools=tuple(t.get("forbidden_tools") or ()),
                          expected_outcome=t.get("expected_outcome")))
    if len(turns) < 2:
        raise ValueError(f"conversation {item.get('id')}: needs at least 2 turns (use `cases:` for one message)")
    merged = {**defaults, "max_steps": CONVERSATION_MAX_STEPS, **item}
    merged.pop("turns")
    merged.update(message=turns[0].customer, turns=tuple(turns),
                  expected_tools=tuple(merged.get("expected_tools") or ()),
                  forbidden_tools=tuple(merged.get("forbidden_tools") or ()),
                  tags=tuple(merged.get("tags") or ()))
    for label in (merged["category"], *merged["tags"]):
        if not MARKER_NAME.fullmatch(str(label)):
            raise ValueError(f"conversation {merged.get('id')}: {label!r} can't be a pytest marker")
    return AgentCase(**merged)


def _load_agent(cases_path: Path, orders_path: Path) -> AgentData:
    raw = yaml.safe_load(cases_path.read_text(encoding="utf-8"))
    defaults = raw.get("defaults", {})
    cases = []
    for item in raw["cases"]:
        merged = {**defaults, **item}
        merged["expected_tools"] = tuple(merged.get("expected_tools") or ())
        merged["forbidden_tools"] = tuple(merged.get("forbidden_tools") or ())
        merged["tags"] = tuple(merged.get("tags") or ())
        for label in (merged["category"], *merged["tags"]):
            if not MARKER_NAME.fullmatch(str(label)):
                raise ValueError(f"case {merged.get('id')}: {label!r} can't be a pytest marker; "
                                 "use letters, digits and underscores, starting with a letter")
        cases.append(AgentCase(**merged))
    for item in raw.get("conversations") or []:
        cases.append(_conversation(item, defaults))
    ids = [c.id for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"agent case ids must be unique; repeated: {duplicates}")
    policy = [PolicyCase(**p) for p in raw.get("policy_cases", [])]
    orders = json.loads(orders_path.read_text(encoding="utf-8"))
    settings = AgentSettings(**(raw.get("settings") or {}))
    return AgentData(cases, orders, policy, settings)


def load_test_data(data_dir: Path = TEST_DATA_DIR) -> TestData:
    return TestData(
        rag=_load_rag(data_dir / "rag_golden.csv"),
        agent=_load_agent(data_dir / "agent_cases.yaml", data_dir / "orders.json"),
    )


testData = load_test_data()

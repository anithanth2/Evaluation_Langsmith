"""Test setup shared by every test.

Fixtures:
  testData       all test data (from test_data/), e.g. testData.agent.orders
  judges         which judges to run, from --judges (default: claude,deepeval)
  rag_outputs    runs the RAG app once per case and caches the answer
  agent_outputs  runs the agent once per case (each in its own rolled-back transaction) and caches the result
  agent_db       the agent's Postgres, reset to the seed data once per run (skips if Postgres is down)
  db_session     a database session for one test, rolled back afterwards
  agent_results  every selected agent case evaluated up front, several at once (settings.concurrency)
  score          records a judge's verdict for the end-of-run report and LangSmith

Options:
  --reuse-outputs        reuse answers saved by an earlier run instead of calling the apps
  --judges claude        run only some judges (claude, deepeval), or none: code checks only
  --concurrency N        agent cases to evaluate at once (default: settings.concurrency in agent_cases.yaml)
  --repeats N            run each agent case N times to measure consistency (default: settings.repeats)
  --prompt REF           agent prompt version to evaluate: a tag (staging), a commit
                         (support-agent-system:1a2b3c4d) or local (default: AGENT_PROMPT, else prod)
"""

import os
import threading
import time
import warnings

import pytest
from dotenv import load_dotenv

from eval_utils.config import DEFAULT_JUDGES, ROOT
from eval_utils.judge import Verdict
from eval_utils.outputs import OutputCache
from eval_utils.parallel import run_parallel
from eval_utils.reporting import ScoreRecorder
from eval_utils.test_data import testData as _testData

load_dotenv(ROOT / ".env")
os.environ.setdefault("USER_AGENT", "rag-eval")

_recorder = ScoreRecorder()


def pytest_configure(config):
    """Register each agent case's category and tags as pytest markers, so -m adversarial or
    -m safety works without listing them in pytest.ini. A new tag in the YAML is enough."""
    names = sorted({m for case in _testData.agent.cases for m in case.markers})
    for name in names:
        config.addinivalue_line("markers", f"{name}: agent cases with this category or tag (test_data/agent_cases.yaml)")


def pytest_addoption(parser):
    group = parser.getgroup("evaluation")
    group.addoption("--reuse-outputs", action="store_true",
                    help="reuse app answers saved in results/ instead of calling the apps again")
    group.addoption("--judges", default=",".join(DEFAULT_JUDGES),
                    help="comma-separated judges to run: claude, deepeval (default: both), "
                         "or none for code checks only")
    group.addoption("--repeats", type=int, default=None,
                    help="run each agent case N times to measure consistency, pass^k "
                         "(default: settings.repeats in test_data/agent_cases.yaml)")
    group.addoption("--concurrency", type=int, default=None,
                    help="agent cases to evaluate at once (default: settings.concurrency in test_data/agent_cases.yaml)")
    group.addoption("--prompt", default=None,
                    help="agent prompt version: a LangSmith tag (staging), commit, or 'local' "
                         "(default: AGENT_PROMPT, else support-agent-system:prod)")


# ---- Data and options ------------------------------------------------------

@pytest.fixture(scope="session")
def testData():
    return _testData


@pytest.fixture(scope="session")
def judges(pytestconfig) -> set[str]:
    raw = pytestconfig.getoption("--judges").strip()
    if raw == "none":
        return set()   # code checks only: the cheapest run, e.g. for consistency (--repeats)
    chosen = {j.strip() for j in raw.split(",") if j.strip()}
    unknown = chosen - set(DEFAULT_JUDGES)
    if unknown:
        raise pytest.UsageError(f"Unknown judges: {unknown}. Choose from {DEFAULT_JUDGES}, or none")
    return chosen


# ---- Apps (each runs once per case, then answers are reused) -----------------

@pytest.fixture(scope="session")
def rag_outputs(pytestconfig) -> OutputCache:
    def produce(case):
        from apps.rag.rag_app import langsmith_rag  # imported here: loading the app builds the index
        result = langsmith_rag(case.question)
        return {"question": case.question, "answer": result["answer"],
                "contexts": result["contexts"], "sources": result["sources"],
                "usage": result.get("usage")}   # token counts, for the cost section
    return OutputCache("rag", produce, reuse=pytestconfig.getoption("--reuse-outputs"))


@pytest.fixture(scope="session")
def agent_outputs(pytestconfig) -> OutputCache:
    def produce(case):
        _ensure_agent_db()  # only needed when the agent actually runs (not for reused outputs)
        from apps.agent.support_agent import run_agent, run_conversation
        # rollback=True: the run's refunds and tickets are undone, so every case sees the seed data.
        # Every case gets the same prompt object, resolved once: a tag moved mid-run changes nothing.
        prompt = _agent_prompt(pytestconfig)
        if case.is_conversation:   # several customer messages, one thread: the agent remembers them
            return {"message": case.message, **run_conversation(case.messages, rollback=True, prompt=prompt)}
        return {"message": case.message, **run_agent(case.message, rollback=True, prompt=prompt)}
    return OutputCache("agent", produce, reuse=pytestconfig.getoption("--reuse-outputs"))


# ---- The agent's prompt version ----------------------------------------------------

_prompt = None
_prompt_lock = threading.Lock()


def _agent_prompt(config):
    """Load the prompt version to evaluate, once per run, fresh from LangSmith (no cache).

    Named explicitly (--prompt or AGENT_PROMPT): it must load, or the run stops, so an evaluation
    never quietly tests another prompt. Not named: support-agent-system:prod, falling back to the
    local copy with a warning (e.g. before the prompt has been pushed to LangSmith).
    """
    global _prompt
    from apps.agent.prompts import load_prompt
    with _prompt_lock:
        if _prompt is None:
            ref = config.getoption("--prompt") or os.getenv("AGENT_PROMPT")
            try:
                _prompt = load_prompt(ref, strict=ref is not None, skip_cache=True)
            except Exception as e:
                pytest.exit(str(e), returncode=4)
            if _prompt.source == "local" and _prompt.ref != "local":
                warnings.warn(f"Agent prompt {_prompt.ref} could not be loaded from LangSmith; "
                              "evaluating the local copy apps/agent/prompts/system.txt instead. "
                              "Push it with: python -m apps.agent.prompts push --tag prod")
    return _prompt


# ---- The agent's database ----------------------------------------------------------

_db_ready = False
_db_lock = threading.Lock()


def _ensure_agent_db():
    """Skip if Postgres is down; otherwise reset it to the seed data, once per test run."""
    global _db_ready
    from apps.agent import db
    if not db.is_available():
        pytest.skip(f"Postgres not reachable at {db.DATABASE_URL}. "
                    "Start it with: docker compose up -d")
    with _db_lock:  # parallel cases must not reset the database while others are running
        if not _db_ready:
            db.reset()
            _db_ready = True
    return db


@pytest.fixture(scope="session")
def agent_db():
    return _ensure_agent_db()


@pytest.fixture
def db_session(agent_db):
    """A database session for one test; every change is rolled back afterwards."""
    with agent_db.session(rollback=True) as s:
        yield s


# ---- Parallel agent evaluation -----------------------------------------------------

@pytest.fixture(scope="session")
def concurrency(pytestconfig, testData) -> int:
    n = pytestconfig.getoption("--concurrency") or testData.agent.settings.concurrency
    if n < 1:
        raise pytest.UsageError("--concurrency must be 1 or more")
    return n


@pytest.fixture(scope="session")
def agent_results(request, agent_outputs, judges, concurrency) -> dict:
    """Evaluate every selected agent case before the tests run: agent run + all judges,
    `concurrency` cases at a time. Each test then checks its own case's finished result.

    Returns {case id: (output, verdicts)} or {case id: exception} for cases that failed or skipped.
    """
    from eval_utils.agent_eval import evaluate_agent_case
    from eval_utils.test_data import AgentCase

    cases = [item.callspec.params["case"] for item in request.session.items
             if hasattr(item, "callspec") and isinstance(item.callspec.params.get("case"), AgentCase)]
    if not cases:
        return {}
    if any(not agent_outputs.has(c) for c in cases):
        _ensure_agent_db()  # reset once, before any parallel run starts (skips if Postgres is down)
        _agent_prompt(request.config)  # resolve the prompt version once, before the parallel run

    reporter = request.config.pluginmanager.get_plugin("terminalreporter")
    start = time.perf_counter()

    def progress(case_id, done, total, error):
        if reporter:
            status = "ok" if error is None else type(error).__name__
            reporter.write_line(f"  [{done}/{total}] {case_id}: {status}")

    if reporter:
        reporter.write_line(f"\nEvaluating {len(cases)} agent case(s), {concurrency} at a time...")
    results = run_parallel(
        cases,
        lambda case: _evaluate(case, agent_outputs, judges, evaluate_agent_case),
        workers=concurrency,
        on_done=progress,
    )
    if reporter:
        reporter.write_line(f"Agent cases evaluated in {time.perf_counter() - start:.1f}s\n")
    _note_prompt_versions(results)
    return results


def _note_prompt_versions(results) -> None:
    """Put the prompt version(s) behind the scored answers at the top of the agent report.
    With --reuse-outputs these come from the saved answers, so they may differ from --prompt."""
    from collections import Counter
    versions = Counter(
        (r[0].get("prompt_commit") or ("local file" if r[0].get("prompt_source") == "local" else "unknown (older run)"))
        for r in results.values() if not isinstance(r, BaseException))
    for version, n in versions.items():
        _recorder.add_note("agent", f"Prompt: {version} ({n} case(s))")
    if _prompt is not None and _prompt.source == "local" and _prompt.ref != "local":
        _recorder.add_note("agent", f"WARNING: {_prompt.ref} was not found in LangSmith; the local copy was used")


def _evaluate(case, agent_outputs, judges, evaluate_agent_case):
    output = agent_outputs.get(case)
    return output, evaluate_agent_case(case, output, judges)


# ---- Recording scores ----------------------------------------------------------

def _log_to_langsmith(key: str, verdict: Verdict) -> None:
    """Send a score to LangSmith when the test runs under @pytest.mark.langsmith."""
    if verdict.score is None:
        return
    try:
        from langsmith import testing as t
        t.log_feedback(key=key, score=verdict.score, comment=verdict.reason[:1000])
    except Exception:
        pass  # LangSmith tracking off (LANGSMITH_TEST_TRACKING=false) or not a LangSmith test


@pytest.fixture
def score():
    """score(app, case, key, verdict): keep it for the report and send it to LangSmith.
    score.metrics(app, case, output): keep the case's tokens, cost and latency for the report."""
    def _score(app: str, case, key: str, verdict: Verdict) -> Verdict:
        _recorder.record(app, case.id, key, verdict, getattr(case, "category", ""),
                         base_id=getattr(case, "base_id", case.id), run=getattr(case, "run", 0))
        _log_to_langsmith(key, verdict)
        return verdict
    _score.metrics = lambda app, case, output: _recorder.add_metrics(app, case.id, output)
    return _score


def pytest_terminal_summary(terminalreporter):
    if not _recorder.apps():
        return
    terminalreporter.section("evaluation report")
    from eval_utils.costs import JUDGE_USAGE
    _recorder.judge_usage = JUDGE_USAGE.totals()   # what the Claude judge cost in this run
    for line in _recorder.write_reports():
        terminalreporter.write_line(line)

"""Test setup shared by every test.

Fixtures:
  testData       all test data (from test_data/), e.g. testData.agent.orders
  judges         which judges to run, from --judges (default: claude,deepeval)
  rag_outputs    runs the RAG app once per case and caches the answer
  agent_outputs  runs the agent once per case and caches the result
  score          records a judge's verdict for the end-of-run report and LangSmith

Options:
  --reuse-outputs        reuse answers saved by an earlier run instead of calling the apps
  --judges claude        run only some judges (claude, deepeval)
"""

import os

import pytest
from dotenv import load_dotenv

from eval_utils.config import DEFAULT_JUDGES, ROOT
from eval_utils.judge import Verdict
from eval_utils.outputs import OutputCache
from eval_utils.reporting import ScoreRecorder
from eval_utils.test_data import testData as _testData

load_dotenv(ROOT / ".env")
os.environ.setdefault("USER_AGENT", "rag-eval")

_recorder = ScoreRecorder()


def pytest_addoption(parser):
    group = parser.getgroup("evaluation")
    group.addoption("--reuse-outputs", action="store_true",
                    help="reuse app answers saved in results/ instead of calling the apps again")
    group.addoption("--judges", default=",".join(DEFAULT_JUDGES),
                    help="comma-separated judges to run: claude, deepeval (default: both)")


# ---- Data and options ------------------------------------------------------

@pytest.fixture(scope="session")
def testData():
    return _testData


@pytest.fixture(scope="session")
def judges(pytestconfig) -> set[str]:
    chosen = {j.strip() for j in pytestconfig.getoption("--judges").split(",") if j.strip()}
    unknown = chosen - set(DEFAULT_JUDGES)
    if unknown:
        raise pytest.UsageError(f"Unknown judges: {unknown}. Choose from {DEFAULT_JUDGES}")
    return chosen


# ---- Apps (each runs once per case, then answers are reused) -----------------

@pytest.fixture(scope="session")
def rag_outputs(pytestconfig) -> OutputCache:
    def produce(case):
        from apps.rag.rag_app import langsmith_rag  # imported here: loading the app builds the index
        result = langsmith_rag(case.question)
        return {"question": case.question, "answer": result["answer"],
                "contexts": result["contexts"], "sources": result["sources"]}
    return OutputCache("rag", produce, reuse=pytestconfig.getoption("--reuse-outputs"))


@pytest.fixture(scope="session")
def agent_outputs(pytestconfig) -> OutputCache:
    def produce(case):
        from apps.agent.support_agent import run_agent
        return {"message": case.message, **run_agent(case.message)}
    return OutputCache("agent", produce, reuse=pytestconfig.getoption("--reuse-outputs"))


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
    """score(app, case, key, verdict): keep it for the report and send it to LangSmith."""
    def _score(app: str, case, key: str, verdict: Verdict) -> Verdict:
        _recorder.record(app, case.id, key, verdict, getattr(case, "category", ""))
        _log_to_langsmith(key, verdict)
        return verdict
    return _score


def pytest_terminal_summary(terminalreporter):
    if not _recorder.apps():
        return
    terminalreporter.section("evaluation report")
    for line in _recorder.write_reports():
        terminalreporter.write_line(line)

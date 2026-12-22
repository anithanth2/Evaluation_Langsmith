"""Cost and latency: token counting, prices, the budget gates and the report section. No API calls."""

from types import SimpleNamespace

import pandas as pd
import pytest
from langchain_core.messages import AIMessage, ToolMessage

import eval_utils.costs as costs
from eval_utils.agent_judges import AGENT_CODE_CHECKS, cost_limit, latency_limit
from eval_utils.test_data import testData

CASE = testData.agent["refund_allowed_alice"]


def test_langchain_usage_is_counted_per_call_with_cache_split_out():
    messages = [
        AIMessage(content="", usage_metadata={"input_tokens": 1500, "output_tokens": 40, "total_tokens": 1540,
                                              "input_token_details": {"cache_read": 1000}}),
        ToolMessage(content="Verified", tool_call_id="1"),
        AIMessage(content="Done", usage_metadata={"input_tokens": 1600, "output_tokens": 60, "total_tokens": 1660}),
    ]
    calls = costs.calls_from_langchain(messages)
    assert calls == [{"input": 500, "output": 40, "cache_read": 1000, "cache_write": 0},
                     {"input": 1600, "output": 60, "cache_read": 0, "cache_write": 0}]
    usage = costs.usage_record("anthropic:claude-haiku-5-5", calls)
    assert usage["model"] == "claude-haiku-5-5" and usage["model_calls"] == 2
    assert usage["input_tokens"] == 3100 and usage["output_tokens"] == 100


def test_anthropic_response_usage():
    response = SimpleNamespace(usage=SimpleNamespace(input_tokens=800, output_tokens=120,
                                                     cache_read_input_tokens=None, cache_creation_input_tokens=0))
    assert costs.call_from_anthropic(response) == {"input": 800, "output": 120, "cache_read": 0, "cache_write": 0}


def test_prices_per_tier():
    short = {"input": 2_000, "output": 500, "cache_read": 10_000, "cache_write": 0}
    assert costs.call_cost("claude-haiku-5-5", short) == pytest.approx((2_000 * 0.10 + 500 * 0.50 + 10_000 * 0.01) / 1e6)
    long = {"input": 150_000, "output": 1_000, "cache_read": 0, "cache_write": 0}
    assert costs.call_cost("claude-haiku-5-5", long) == pytest.approx((150_000 * 0.50 + 1_000 * 2.50) / 1e6)
    judge = {"input": 1_000, "output": 300, "cache_read": 0, "cache_write": 0}
    assert costs.call_cost("claude-sonnet-5-5", judge) == pytest.approx((1_000 * 2 + 300 * 10) / 1e6)
    assert costs.call_cost("some-other-model", judge) is None


def test_cost_of_missing_usage_is_none_not_zero():
    assert costs.cost_of(None) is None and costs.cost_of({"model": "claude-haiku-5-5", "calls": []}) is None


def test_meter_adds_up_calls():
    meter = costs.UsageMeter()
    meter.add("claude-sonnet-5-5", {"input": 1_000, "output": 100, "cache_read": 0, "cache_write": 0})
    meter.add("claude-sonnet-5-5", {"input": 1_000, "output": 100, "cache_read": 0, "cache_write": 0})
    t = meter.totals()
    assert t["calls"] == 2 and t["cost_usd"] == pytest.approx(2 * (1_000 * 2 + 100 * 10) / 1e6)


def _output(input_tokens, latency):
    calls = [{"input": input_tokens, "output": 100, "cache_read": 0, "cache_write": 0}]
    return {"tool_calls": [], "usage": costs.usage_record("claude-haiku-5-5", calls), "latency_s": latency}


def _limits(monkeypatch, cost=None, latency=None):
    """The checks read testData.agent.settings; swap in settings with these limits."""
    from eval_utils.test_data import AgentSettings
    fake = SimpleNamespace(agent=SimpleNamespace(settings=AgentSettings(max_cost_per_case=cost, max_latency_s=latency)))
    monkeypatch.setattr("eval_utils.test_data.testData", fake)


def test_budget_checks_are_gates(monkeypatch):
    assert "cost_limit" in AGENT_CODE_CHECKS and "latency_limit" in AGENT_CODE_CHECKS   # code_* = gates
    _limits(monkeypatch, cost=0.001, latency=10)
    cheap, pricey = _output(2_000, 3.0), _output(20_000, 12.5)          # $0.00025 vs $0.00205
    assert cost_limit(CASE, cheap).score == 1 and cost_limit(CASE, pricey).score == 0
    assert "limit $0.001" in cost_limit(CASE, pricey).reason
    assert latency_limit(CASE, cheap).score == 1 and latency_limit(CASE, pricey).score == 0


def test_budget_checks_skip_without_data_or_limit(monkeypatch):
    _limits(monkeypatch, cost=0.001, latency=10)
    old = {"tool_calls": []}                                            # saved before costs were recorded
    assert cost_limit(CASE, old).score is None and latency_limit(CASE, old).score is None
    _limits(monkeypatch, cost=None, latency=None)
    assert cost_limit(CASE, _output(20_000, 99)).score is None          # no limit set: not checked
    assert latency_limit(CASE, _output(20_000, 99)).score is None


def test_settings_reject_non_positive_limits():
    from eval_utils.test_data import AgentSettings
    with pytest.raises(ValueError, match="max_cost_per_case"):
        AgentSettings(max_cost_per_case=0)
    assert AgentSettings(max_latency_s=None).max_latency_s is None


def test_report_has_cost_and_latency_section(tmp_path, monkeypatch):
    import eval_utils.reporting as rep
    from eval_utils.judge import Verdict
    monkeypatch.setattr(rep, "RESULTS_DIR", tmp_path)
    recorder = rep.ScoreRecorder()
    for i, (tokens, latency) in enumerate([(2_000, 2.0), (4_000, 3.0), (20_000, 9.0)]):
        recorder.record("agent", f"case{i}", "code_tool_selection", Verdict(1, "ok"))
        recorder.add_metrics("agent", f"case{i}", _output(tokens, latency))
    recorder.record("agent", "old", "code_tool_selection", Verdict(1, "ok"))
    recorder.add_metrics("agent", "old", {"tool_calls": []})
    recorder.judge_usage = {"calls": 4, "cost_usd": 0.02, "input_tokens": 0, "output_tokens": 0}
    lines = recorder.write_reports()
    report = (tmp_path / "agent_report.md").read_text()
    assert "## Cost and latency" in report
    assert "for 3 case(s)" in report and "1 case(s) have no token counts" in report
    assert "Claude judge, whole run:** $0.0200 for 4 call(s)" in report
    assert "median 3.0s" in report and "| case2 |" in report                 # most expensive listed
    assert any(line.startswith("  cost:") for line in lines)
    df = pd.read_csv(tmp_path / "agent_scores.csv")
    assert {"cost_usd", "latency_s", "model_calls"} <= set(df.columns)
    assert "Judge" in report and "cost_usd |" not in report.split("## Cost")[0]  # not treated as a judge


def test_model_objects_are_named_and_unknown_models_have_no_price():
    assert costs.model_id(SimpleNamespace(model="claude-haiku-5-5")) == "claude-haiku-5-5"
    class Stand_in: pass
    usage = costs.usage_record(Stand_in(), [{"input": 10, "output": 1, "cache_read": 0, "cache_write": 0}])
    assert usage["model"] == "Stand_in" and costs.cost_of(usage) is None


def test_rag_app_saves_token_counts_even_with_tracing_on(monkeypatch):
    """call_claude is @traceable, which runs it in a copied context; the token counts must still
    reach langsmith_rag's output. The retriever and Anthropic client are replaced with stubs."""
    import importlib
    import sys
    import types
    doc = SimpleNamespace(page_content="ctx", metadata={"source": "s"})
    stub = types.ModuleType("apps.rag.retriever")
    stub.get_vector_db_retriever = lambda **k: SimpleNamespace(invoke=lambda q: [doc])
    monkeypatch.setitem(sys.modules, "apps.rag.retriever", stub)
    monkeypatch.delitem(sys.modules, "apps.rag.rag_app", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")   # nothing listens: traces are dropped
    rag = importlib.import_module("apps.rag.rag_app")
    response = SimpleNamespace(content=[SimpleNamespace(type="text", text="Answer")], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=900, output_tokens=50,
                                                     cache_read_input_tokens=0, cache_creation_input_tokens=0))
    monkeypatch.setattr(rag, "client", SimpleNamespace(messages=SimpleNamespace(create=lambda **k: response)))
    out = rag.langsmith_rag("question")
    assert out["usage"]["model_calls"] == 1 and out["usage"]["input_tokens"] == 900
    assert costs.cost_of(out["usage"]) == pytest.approx((900 * 0.10 + 50 * 0.50) / 1e6)
    monkeypatch.delitem(sys.modules, "apps.rag.rag_app")

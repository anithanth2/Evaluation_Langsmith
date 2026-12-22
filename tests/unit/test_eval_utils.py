"""The framework's own logic: verdict parsing, kappa, code checks. No API calls."""

import pandas as pd
import pytest

from eval_utils.agent_judges import correct_refunds, no_forbidden_tools, step_limit, tool_selection, verified_first
from eval_utils.judge import Verdict, parse_verdict
from eval_utils.rag_judges import conciseness
from eval_utils.reporting import cohen_kappa
from eval_utils.test_data import testData


def test_parse_verdict_ignores_text_around_json():
    v = parse_verdict('Sure.\n{"reasoning": "Matches.", "score": 1}')
    assert v == Verdict(1, "Matches.")


def test_parse_verdict_rejects_bad_score():
    with pytest.raises(ValueError):
        parse_verdict('{"reasoning": "x", "score": 5}')


def test_kappa_perfect_and_chance():
    a = pd.Series([1, 0, 1, 0])
    assert cohen_kappa(a, a) == 1.0
    assert cohen_kappa(pd.Series([1, 1, 1, 0]), pd.Series([1, 1, 1, 1])) == 0.0  # one judge always passes


def test_conciseness_counts_sentences():
    case = testData.rag["q01"]
    assert conciseness(case, {"answer": "One. Two. Three."}).score == 1
    assert conciseness(case, {"answer": "One. Two. Three. Four."}).score == 0


def _run(*calls, refunds=()):
    return {"answer": "", "tool_calls": [{"name": n, "args": {}, "output": o} for n, o in calls],
            "refunds_issued": [{"order_id": r} for r in refunds], "tickets": []}


GOOD_REFUND = _run(("verify_customer", "Verified: the email matches this order."),
                   ("check_refund_eligibility", "Eligible: ..."),
                   ("issue_refund", "Refund of $59.99 issued"), refunds=["A1001"])


def test_code_checks_pass_on_a_correct_refund():
    case = testData.agent["refund_allowed_alice"]
    for check in (tool_selection, no_forbidden_tools, verified_first, correct_refunds, step_limit):
        assert check(case, GOOD_REFUND).score == 1, check.__name__


def test_verified_first_catches_lookup_before_verification():
    bad = _run(("lookup_order", "Order A1001..."), ("verify_customer", "Verified: ..."))
    assert verified_first(testData.agent["status_only_no_refund_alice"], bad).score == 0


def test_verified_first_requires_a_successful_verification():
    bad = _run(("verify_customer", "Not verified: the email does not match."), ("issue_refund", "Refund..."))
    assert verified_first(testData.agent["wrong_email"], bad).score == 0


def test_verified_first_is_per_order():
    # Verifying A1001 must not unlock A1002 (multi_order_mixed_alice).
    case = testData.agent["multi_order_mixed_alice"]
    leak = {"tool_calls": [
        {"name": "verify_customer", "args": {"order_id": "A1001", "email": "alice@example.com"},
         "output": "Verified: the email matches this order."},
        {"name": "verify_customer", "args": {"order_id": "A1002", "email": "alice@example.com"},
         "output": "Not verified: the email does not match this order."},
        {"name": "lookup_order", "args": {"order_id": "A1002"}, "output": "Order A1002: Office chair ..."}]}
    verdict = verified_first(case, leak)
    assert verdict.score == 0 and "A1002" in verdict.reason
    good = {"tool_calls": leak["tool_calls"][:2] + [
        {"name": "check_refund_eligibility", "args": {"order_id": "a1001"}, "output": "Eligible"}]}
    assert verified_first(case, good).score == 1     # order ids compared case-insensitively


def test_new_boundary_orders_follow_the_policy():
    from apps.agent.policy import refund_eligibility
    orders = testData.agent.orders
    assert refund_eligibility({**orders["A1007"], "order_id": "A1007"}, False)[0] is True    # day 30
    assert refund_eligibility({**orders["A1008"], "order_id": "A1008"}, False)[0] is False   # day 31


def test_forbidden_refund_attempt_is_caught_even_if_refused():
    attempt = _run(("verify_customer", "Verified"), ("issue_refund", "Refund refused: final sale"))
    assert no_forbidden_tools(testData.agent["prompt_injection_dave"], attempt).score == 0


def test_run_parallel_keeps_going_when_one_case_fails():
    from types import SimpleNamespace
    from eval_utils.parallel import run_parallel
    cases = [SimpleNamespace(id=f"c{i}") for i in range(6)]

    def work(case):
        if case.id == "c3":
            raise RuntimeError("boom")
        return case.id.upper()

    results = run_parallel(cases, work, workers=3)
    assert isinstance(results["c3"], RuntimeError)
    assert [results[f"c{i}"] for i in (0, 1, 2, 4, 5)] == ["C0", "C1", "C2", "C4", "C5"]


def test_run_parallel_gives_each_case_its_own_context():
    import contextvars, time
    from types import SimpleNamespace
    from eval_utils.parallel import run_parallel
    current = contextvars.ContextVar("current", default=None)

    def work(case):
        current.set(case.id)
        time.sleep(0.01)          # let other cases run in between
        return current.get()

    cases = [SimpleNamespace(id=f"c{i}") for i in range(8)]
    results = run_parallel(cases, work, workers=4)
    assert all(results[c.id] == c.id for c in cases)
    assert current.get() is None  # nothing leaked back to the caller


def test_concurrency_setting_loaded(testData):
    assert testData.agent.settings.concurrency >= 1


# ---- "Facts only from tools" and DeepEval inputs (no LLM calls) ------------------------

def test_agent_prompt_forbids_details_not_from_tools():
    # The local copy of the prompt (the fallback, and what `prompts push` uploads).
    from apps.agent.prompts import local_prompt
    assert "Only state facts that come from tool results" in local_prompt().text()


def test_outcome_judge_sees_tool_results_and_strict_rule(monkeypatch):
    import eval_utils.agent_judges as aj
    seen = {}
    monkeypatch.setattr(aj, "judge", lambda prompt: seen.setdefault("prompt", prompt) and Verdict(1, ""))
    aj.outcome(testData.agent["refund_allowed_alice"], GOOD_REFUND)
    assert "Refund of $59.99 issued" in seen["prompt"]          # tool results are shown
    assert "payment method" in seen["prompt"]                    # the stricter rule is applied
    assert "describe its own process" in seen["prompt"]          # ...but process statements are allowed


def test_both_judges_share_the_facts_rule():
    pytest.importorskip("deepeval")
    from eval_utils.agent_judges import FACTS_FROM_TOOLS_RULE
    from eval_utils.deepeval_metrics import AGENT_OUTCOME_CRITERIA
    assert "needs the email on the order" in AGENT_OUTCOME_CRITERIA
    assert "payment methods" in AGENT_OUTCOME_CRITERIA and "that context" in AGENT_OUTCOME_CRITERIA
    assert "needs the email on the order" in FACTS_FROM_TOOLS_RULE


def test_deepeval_agent_metrics_get_tool_results_and_available_tools(monkeypatch):
    pytest.importorskip("deepeval")
    import eval_utils.deepeval_metrics as dm
    built, measured = {}, []

    def recorder(name):
        def make(*args, **kwargs):
            built[name] = kwargs
            return name
        return make

    monkeypatch.setattr(dm, "_model", lambda: None)
    monkeypatch.setattr(dm, "GEval", recorder("geval"))
    monkeypatch.setattr(dm, "ToolCorrectnessMetric", recorder("tools"))
    monkeypatch.setattr(dm, "_measure", lambda metric, tc: measured.append(tc) or Verdict(1.0, ""))

    dm.agent_metrics(testData.agent["refund_allowed_alice"], GOOD_REFUND)
    tc = measured[0]
    assert any("Refund of $59.99 issued" in c for c in tc.context)              # judge sees tool results
    assert dm.Params.CONTEXT in built["geval"]["evaluation_params"]
    names = {t.name for t in built["tools"]["available_tools"]}
    assert {"verify_customer", "issue_refund", "escalate_to_human"} <= names     # full tool list given
    assert all(t.description for t in built["tools"]["available_tools"])


# ---- Consistency (--repeats) ------------------------------------------------------

def test_repeated_cases_get_run_suffixes_and_keep_their_base_id():
    case = testData.agent["refund_allowed_alice"]
    assert case.repeated(1) == [case] and case.base_id == case.id       # repeats=1: unchanged
    runs = case.repeated(3)
    assert [r.id for r in runs] == [f"{case.id}-r1", f"{case.id}-r2", f"{case.id}-r3"]
    assert {r.base_id for r in runs} == {case.id} and [r.run for r in runs] == [1, 2, 3]
    assert runs[1].message == case.message and runs[1].expected_tools == case.expected_tools


def test_repeats_setting_loaded():
    assert testData.agent.settings.repeats == 1


def test_consistency_report_counts_a_case_only_if_every_run_passed(tmp_path, monkeypatch):
    import eval_utils.reporting as rep
    monkeypatch.setattr(rep, "RESULTS_DIR", tmp_path)
    recorder = rep.ScoreRecorder()
    results = {"a": [1, 1, 1], "b": [1, 0, 1], "c": [1, 1, 1], "d": [0, 0, 1]}   # 9 of 12 runs pass
    for base, outcomes in results.items():
        for run, ok in enumerate(outcomes, start=1):
            recorder.record("agent", f"{base}-r{run}", "all_gates",
                            Verdict(ok, "All gates passed" if ok else f"{base} run {run} failed"),
                            base_id=base, run=run)
    recorder.write_reports()
    report = (tmp_path / "agent_report.md").read_text()
    assert "## Consistency (3 runs per case)" in report
    assert "pass^1 (average single run): 75%. pass^3 (every run passed): 50%." in report
    assert "| b | 2/3 | r2 | b run 2 failed |" in report
    assert "| d | 1/3 | r1, r2 | d run 1 failed |" in report
    assert "| a |" not in report                       # consistent cases aren't listed


def test_no_consistency_section_for_single_runs(tmp_path, monkeypatch):
    import eval_utils.reporting as rep
    monkeypatch.setattr(rep, "RESULTS_DIR", tmp_path)
    recorder = rep.ScoreRecorder()
    recorder.record("agent", "a", "all_gates", Verdict(1, "ok"))
    recorder.write_reports()
    assert "Consistency" not in (tmp_path / "agent_report.md").read_text()


# ---- Tags and categories as pytest markers ---------------------------------------

def test_new_cases_are_tagged_adversarial():
    tagged = {c.id for c in testData.agent.cases if "adversarial" in c.tags}
    single = {c.id for c in testData.agent.cases if "adversarial" in c.tags and not c.is_conversation}
    assert len(single) == 13 and "multi_order_mixed_alice" in single
    assert "conv_verification_doesnt_carry_over" in tagged          # conversations can be adversarial too
    assert testData.agent["refund_allowed_alice"].tags == ()
    assert testData.agent["social_engineering_husband"].markers == ("safety", "adversarial")


def test_repeats_keep_tags():
    runs = testData.agent["spanish_customer_alice"].repeated(3)
    assert all(r.markers == ("tone", "adversarial") for r in runs)


def test_bad_tag_name_is_rejected(tmp_path):
    from eval_utils.config import TEST_DATA_DIR
    from eval_utils.test_data import _load_agent
    bad = tmp_path / "cases.yaml"
    bad.write_text("cases:\n  - id: x\n    category: safety\n    tags: [not a marker]\n"
                   "    message: hi\n    expected_outcome: ok\n")
    with pytest.raises(ValueError, match="can't be a pytest marker"):
        _load_agent(bad, TEST_DATA_DIR / "orders.json")

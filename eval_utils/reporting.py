"""Collect every judge's score during a pytest run and write a report at the end.

For each app it writes:
  results/<app>_scores.csv   one row per case, one column per judge (plus reasons)
  results/<app>_report.md    averages, pass rates, judge agreement (Cohen's kappa), disagreements,
                             and consistency (pass^k) when cases were run several times (--repeats)
"""

from collections import defaultdict

import pandas as pd

from eval_utils.config import DEEPEVAL_THRESHOLD, RESULTS_DIR
from eval_utils.judge import Verdict

# Columns that describe a row rather than score it.
INFO_COLUMNS = ("id", "category", "base_id", "run")
# Measurements per case (from the app's saved output), shown in the cost and latency section.
METRIC_COLUMNS = ("model_calls", "input_tokens", "output_tokens", "cost_usd", "latency_s")

# Judges that measure the same thing, compared in the report: (label, judge A, judge B).
AGREEMENT_PAIRS = {
    "rag": [
        ("Correctness", "claude_correctness", "deepeval_correctness"),
        ("Groundedness / faithfulness", "claude_groundedness", "deepeval_faithfulness"),
        ("Answer relevance", "claude_answer_relevance", "deepeval_answer_relevancy"),
        ("Retrieval (recall)", "claude_retrieval_relevance", "deepeval_contextual_recall"),
    ],
    "agent": [
        ("Outcome", "claude_outcome", "deepeval_outcome"),
        ("Tool selection", "code_tool_selection", "deepeval_tool_correctness"),
    ],
}


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    """Agreement between two pass/fail raters, corrected for chance (1 perfect, 0 chance level)."""
    a, b = a.astype(int), b.astype(int)
    observed = (a == b).mean()
    p_a, p_b = a.mean(), b.mean()
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def _as_pass(key: str, series: pd.Series) -> pd.Series:
    """DeepEval scores 0-1 -> pass/fail at the threshold; others are already 1/0."""
    s = pd.to_numeric(series, errors="coerce")
    if key.startswith("deepeval_"):
        return (s >= DEEPEVAL_THRESHOLD).astype("Int64").where(s.notna())
    return s.astype("Int64")


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]).replace("|", "/").replace("\n", " ") for c in cols) + " |")
    return "\n".join(lines)


class ScoreRecorder:
    def __init__(self):
        self._rows = defaultdict(dict)   # (app, case_id) -> {column: value}
        self._notes = defaultdict(list)  # app -> lines shown at the top of its report
        self.judge_usage: dict | None = None  # Claude judge totals for the whole run (set before writing)

    def add_metrics(self, app: str, case_id: str, output: dict) -> None:
        """Save a case's tokens, cost and latency from the app's output (for the cost section)."""
        from eval_utils.costs import cost_of
        usage = output.get("usage") or {}
        self._rows[(app, case_id)].update({
            "model_calls": usage.get("model_calls"), "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"), "cost_usd": cost_of(usage),
            "latency_s": output.get("latency_s")})

    def add_note(self, app: str, line: str) -> None:
        """A line for the top of the app's report, e.g. which prompt version was evaluated."""
        if line not in self._notes[app]:
            self._notes[app].append(line)

    def record(self, app: str, case_id: str, key: str, verdict: Verdict, category: str = "",
               base_id: str | None = None, run: int = 0) -> None:
        """base_id and run: for repeated cases (refund_allowed_alice-r2 -> refund_allowed_alice, run 2)."""
        row = self._rows[(app, case_id)]
        row.update({"id": case_id, "category": category, "base_id": base_id or case_id, "run": run,
                    key: verdict.score, f"{key}_reason": verdict.reason})

    def apps(self) -> list[str]:
        return sorted({app for app, _ in self._rows})

    def frame(self, app: str) -> pd.DataFrame:
        rows = [r for (a, _), r in self._rows.items() if a == app]
        df = pd.DataFrame(rows).sort_values(["base_id", "run", "id"])
        metrics = [c for c in METRIC_COLUMNS if c in df]
        scores = [c for c in df.columns if c not in INFO_COLUMNS + METRIC_COLUMNS and not c.endswith("_reason")]
        return df[list(INFO_COLUMNS) + metrics + scores + [f"{c}_reason" for c in scores]]

    def write_reports(self) -> list[str]:
        """Write CSV + markdown per app. Returns summary lines for the terminal."""
        lines = []
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        for app in self.apps():
            df = self.frame(app)
            df.to_csv(RESULTS_DIR / f"{app}_scores.csv", index=False)
            report, summary = self._report(app, df)
            (RESULTS_DIR / f"{app}_report.md").write_text(report, encoding="utf-8")
            lines += [f"[{app}] {len(df)} cases scored", *(f"  {n}" for n in self._notes[app]), *summary,
                      f"  report: results/{app}_report.md, scores: results/{app}_scores.csv"]
        return lines

    def _report(self, app: str, df: pd.DataFrame) -> tuple[str, list[str]]:
        score_cols = [c for c in df.columns if c not in INFO_COLUMNS + METRIC_COLUMNS and not c.endswith("_reason")]
        stats = []
        for col in score_cols:
            p = _as_pass(col, df[col])
            if p.notna().any():
                stats.append({"Judge": col, "n": int(p.notna().sum()), "Pass rate": f"{p.mean():.0%}",
                              "Average score": round(pd.to_numeric(df[col], errors="coerce").mean(), 2)})
        sections = [f"# {app} evaluation report\n", f"{len(df)} cases. DeepEval passes at {DEEPEVAL_THRESHOLD}.\n",
                    *(f"- {n}" for n in self._notes[app]), "",
                    "## Scores by judge\n", _md_table(pd.DataFrame(stats)), ""]
        summary = [f"  {s['Judge']:<32} pass {s['Pass rate']:>4}  (n={s['n']})" for s in stats]

        agree_rows, dis_rows = [], []
        for label, a_col, b_col in AGREEMENT_PAIRS.get(app, []):
            if a_col not in df or b_col not in df:
                continue
            a, b = _as_pass(a_col, df[a_col]), _as_pass(b_col, df[b_col])
            both = a.notna() & b.notna()
            if not both.any():
                continue
            agree_rows.append({"Metric": label, "Judges": f"{a_col} vs {b_col}", "n": int(both.sum()),
                               "Agreement": f"{(a[both] == b[both]).mean():.0%}",
                               "Cohen's kappa": f"{cohen_kappa(a[both], b[both]):.2f}"})
            for i in df.index[both & (a != b)]:
                dis_rows.append({"id": df.at[i, "id"], "Metric": label,
                                 a_col: df.at[i, a_col], b_col: round(float(df.at[i, b_col]), 2),
                                 "Reason (B)": str(df.at[i, f"{b_col}_reason"])[:150]})
        if agree_rows:
            sections += ["## Judge agreement\n", _md_table(pd.DataFrame(agree_rows)), "",
                         "Kappa: above 0.8 strong, 0.6-0.8 substantial, below 0.4 weak. "
                         "A judge that passes everything gets kappa 0 even at high agreement.\n",
                         f"## Disagreements ({len(dis_rows)})\n",
                         _md_table(pd.DataFrame(dis_rows).fillna("")) if dis_rows else "None.", ""]
        consistency, consistency_summary = _consistency(df)
        sections += consistency
        summary += consistency_summary
        cost, cost_summary = _cost_and_latency(app, df, self.judge_usage)
        sections += cost
        summary += cost_summary
        return "\n".join(sections), summary


def _money(x) -> str:
    return "not recorded" if x is None or pd.isna(x) else f"${x:.4f}" if x >= 0.01 else f"${x:.5f}"


def _cost_and_latency(app: str, df: pd.DataFrame, judge_usage: dict | None) -> tuple[list[str], list[str]]:
    """What the app's model calls cost, how long cases took, and what the Claude judge cost."""
    from eval_utils.costs import PRICES_SOURCE
    if "cost_usd" not in df and "latency_s" not in df:
        return [], []
    lines, summary = ["## Cost and latency\n"], []
    cost = pd.to_numeric(df.get("cost_usd"), errors="coerce") if "cost_usd" in df else pd.Series(dtype=float)
    lat = pd.to_numeric(df.get("latency_s"), errors="coerce") if "latency_s" in df else pd.Series(dtype=float)
    app_total = float(cost.sum()) if cost.notna().any() else None
    if app_total is not None:
        n = int(cost.notna().sum())
        tokens_in = pd.to_numeric(df["input_tokens"], errors="coerce").mean()
        tokens_out = pd.to_numeric(df["output_tokens"], errors="coerce").mean()
        calls = pd.to_numeric(df["model_calls"], errors="coerce").mean()
        lines.append(f"- **{app} model calls:** {_money(app_total)} for {n} case(s), {_money(app_total / n)} per case "
                     f"on average ({calls:.1f} model calls, {tokens_in:,.0f} input + {tokens_out:,.0f} output tokens).")
        if cost.isna().any():
            lines.append(f"- {int(cost.isna().sum())} case(s) have no token counts (saved before costs were recorded).")
        summary.append(f"  cost: {_money(app_total)} for {n} case(s) of {app} model calls")
    else:
        lines.append(f"- **{app} model calls:** not recorded (saved before costs were recorded, or no price for the model).")
    if judge_usage and judge_usage.get("calls"):
        judge_cost = judge_usage["cost_usd"]
        share = (f" ({judge_cost / (judge_cost + app_total):.0%} of the app + judge total)"
                 if judge_cost is not None and app_total else "")
        lines.append(f"- **Claude judge, whole run:** {_money(judge_cost)} for {judge_usage['calls']} call(s){share}. "
                     "DeepEval's cost isn't measured.")
        summary.append(f"  Claude judge cost, whole run: {_money(judge_cost)} ({judge_usage['calls']} calls)")
    if lat.notna().any():
        lines.append(f"- **Latency per case:** median {lat.median():.1f}s, 95th percentile {lat.quantile(0.95):.1f}s, "
                     f"slowest {lat.max():.1f}s (with --reuse-outputs: as measured when the answers were saved).")
        summary.append(f"  latency: median {lat.median():.1f}s, p95 {lat.quantile(0.95):.1f}s")
    if cost.notna().any():
        top = df.assign(_c=cost).dropna(subset=["_c"]).nlargest(5, "_c")
        lines += ["", "Most expensive cases:\n", _md_table(pd.DataFrame({
            "Case": top["id"], "Model calls": top["model_calls"].astype("Int64"),
            "Tokens (in + out)": (top["input_tokens"] + top["output_tokens"]).astype("Int64"),
            "Cost": top["_c"].map(_money),
            "Latency": top["latency_s"].map(lambda v: "-" if pd.isna(v) else f"{v:.1f}s")}))]
    lines += ["", f"Prices: {PRICES_SOURCE}. Edit PRICES in eval_utils/costs.py if they change.", ""]
    return lines, summary


def _consistency(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """pass^k: a case counts only if ALL its runs passed every gate (the all_gates column)."""
    if "all_gates" not in df or df["run"].max() < 1:
        return [], []
    passed = pd.to_numeric(df["all_gates"], errors="coerce")
    groups = df.assign(passed=passed).groupby("base_id", sort=True)
    k = int(groups.size().max())
    pass_1 = passed.mean()                                   # average single run
    pass_k = groups["passed"].apply(lambda p: bool((p == 1).all())).mean()   # every run passed
    rows = []
    for base_id, g in groups:
        if (g["passed"] == 1).all():
            continue
        failing = g[g["passed"] != 1]
        rows.append({"Case": base_id, "Passed": f"{int((g['passed'] == 1).sum())}/{len(g)}",
                     "Failing runs": ", ".join(f"r{r}" for r in failing["run"]),
                     "First failure": str(failing["all_gates_reason"].iloc[0])[:150]})
    sections = [f"## Consistency ({k} runs per case)\n",
                f"pass^1 (average single run): {pass_1:.0%}. pass^{k} (every run passed): {pass_k:.0%}.\n",
                "A case counts toward pass^k only if all its runs passed every gate. "
                "The gap between the two numbers is how much a single run overstates reliability. "
                "Below: every case that failed at least one run (0/k is a consistent failure, "
                "anything between 0 and k is a flaky case).\n",
                _md_table(pd.DataFrame(rows)) if rows else f"Every case passed all {k} runs.", ""]
    summary = [f"  consistency: pass^1 {pass_1:.0%}, pass^{k} {pass_k:.0%}"
               + (f"  ({len(rows)} case(s) failed at least one run)" if rows else "")]
    return sections, summary

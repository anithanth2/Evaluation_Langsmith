"""Combined report: compare LangSmith and DeepEval scores, and check both against human labels.

Inputs:   results/langsmith_scores.csv, results/deepeval_scores.csv,
          data/human_labels.csv (optional, filled in by you)
Outputs:  results/comparison.csv (one row per question and metric) and results/report.md
"""

import random

import pandas as pd

from evals.config import DATA_DIR, RESULTS_DIR
from evals.generate import load_outputs

DEEPEVAL_THRESHOLD = 0.7     # DeepEval scores 0-1; at or above this counts as a pass
HUMAN_LABELS = DATA_DIR / "human_labels.csv"

# (label, LangSmith column, DeepEval column): metrics that measure the same thing.
METRIC_PAIRS = [
    ("Correctness", "correctness", "correctness"),
    ("Groundedness / faithfulness", "groundedness", "faithfulness"),
    ("Answer relevance", "answer_relevance", "answer_relevancy"),
    ("Retrieval (recall)", "retrieval_relevance", "contextual_recall"),
]
# Human label columns and the LangSmith/DeepEval columns they are checked against.
HUMAN_PAIRS = [
    ("human_correct", "correctness", "correctness"),
    ("human_grounded", "groundedness", "faithfulness"),
]


# ---- Helpers -----------------------------------------------------------------

def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    """Agreement between two pass/fail raters, corrected for agreement by chance.

    1 = perfect, 0 = no better than chance, below 0 = worse than chance.
    Rough guide: above 0.8 strong, 0.6-0.8 substantial, 0.4-0.6 moderate.
    """
    a, b = a.astype(int), b.astype(int)
    observed = (a == b).mean()
    p_a, p_b = a.mean(), b.mean()
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def _load(name: str) -> pd.DataFrame:
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the matching command in run_eval.py first.")
    return pd.read_csv(path, dtype={"id": str})


def _to_pass(series: pd.Series, threshold: float | None = None) -> pd.Series:
    """Turn scores into 1/0 pass/fail, keeping n/a as empty."""
    if threshold is not None:
        return (series >= threshold).astype("Int64").where(series.notna())
    return series.astype("Int64")


def _agreement_row(label: str, a: pd.Series, b: pd.Series, a_name: str, b_name: str) -> dict:
    both = a.notna() & b.notna()
    a, b = a[both], b[both]
    if both.sum() == 0:
        return {"Metric": label, "n": 0}
    return {
        "Metric": label,
        "n": int(both.sum()),
        f"{a_name} pass rate": f"{a.mean():.0%}",
        f"{b_name} pass rate": f"{b.mean():.0%}",
        "Agreement": f"{(a == b).mean():.0%}",
        "Cohen's kappa": f"{cohen_kappa(a, b):.2f}",
    }


def _md_table(df: pd.DataFrame) -> str:
    """Markdown table without needing the optional 'tabulate' package."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]).replace("|", "/").replace("\n", " ") for c in cols) + " |")
    return "\n".join(lines)


# ---- Human labelling template ------------------------------------------------

def make_label_template(n: int = 20, seed: int = 7) -> None:
    """Write data/human_labels.csv with questions to label by hand.

    Questions where LangSmith and DeepEval disagree on correctness come first,
    because those are where a human verdict tells you the most.
    """
    if HUMAN_LABELS.exists():
        print(f"{HUMAN_LABELS} already exists; not overwriting your labels.")
        return
    outputs = {r["id"]: r for r in load_outputs() if not r.get("error")}
    merged = _merged()
    disagree = merged.index[(merged["ls_correctness"] != merged["de_correctness"])
                            & merged["ls_correctness"].notna() & merged["de_correctness"].notna()].tolist()
    rest = [i for i in outputs if i not in disagree]
    random.Random(seed).shuffle(rest)
    chosen = sorted((disagree + rest)[:n])

    rows = []
    for i in chosen:
        r = outputs[i]
        rows.append({
            "id": i,
            "question": r["question"],
            "reference_answer": r["reference_answer"],
            "app_answer": r["answer"],
            "retrieved_chunks": " ||| ".join(c[:600] for c in r["contexts"]),
            "human_correct": "",    # fill 1 (correct) or 0 (wrong)
            "human_grounded": "",   # fill 1 (every claim is in the chunks) or 0
            "notes": "",
        })
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(HUMAN_LABELS, index=False)
    print(f"Wrote {len(rows)} questions to {HUMAN_LABELS} ({len([i for i in chosen if i in disagree])} "
          "are LangSmith/DeepEval disagreements). Fill human_correct and human_grounded with 1 or 0, "
          "then run:  python run_eval.py report")


# ---- Report ------------------------------------------------------------------

def _merged() -> pd.DataFrame:
    ls = _load("langsmith_scores.csv").set_index("id")
    de = _load("deepeval_scores.csv").set_index("id")
    out = pd.DataFrame(index=sorted(set(ls.index) | set(de.index)))
    out["category"] = ls["category"].combine_first(de["category"])
    for _, ls_col, de_col in METRIC_PAIRS:
        out[f"ls_{ls_col}"] = _to_pass(ls[ls_col]) if ls_col in ls else pd.NA
        out[f"de_{de_col}"] = _to_pass(de[de_col], DEEPEVAL_THRESHOLD) if de_col in de else pd.NA
        out[f"de_{de_col}_score"] = de[de_col] if de_col in de else pd.NA
        if f"{de_col}_reason" in de:
            out[f"de_{de_col}_reason"] = de[f"{de_col}_reason"]
    return out


def build_report() -> str:
    merged = _merged()
    sections = ["# RAG evaluation report: LangSmith vs DeepEval\n",
                f"{len(merged)} questions. DeepEval scores count as a pass at {DEEPEVAL_THRESHOLD} or above.\n"]

    # 1. Tool vs tool
    rows = [_agreement_row(label, merged[f"ls_{l}"], merged[f"de_{d}"], "LangSmith", "DeepEval")
            for label, l, d in METRIC_PAIRS]
    sections += ["## How often the two judges agree\n", _md_table(pd.DataFrame(rows)), ""]

    # 2. Disagreements
    dis_rows = []
    for label, l, d in METRIC_PAIRS:
        a, b = merged[f"ls_{l}"], merged[f"de_{d}"]
        mask = a.notna() & b.notna() & (a != b)
        for i in merged.index[mask]:
            reason = str(merged.at[i, f"de_{d}_reason"]) if f"de_{d}_reason" in merged else ""
            dis_rows.append({
                "id": i, "Metric": label,
                "LangSmith": "pass" if a[i] == 1 else "fail",
                "DeepEval": f"{merged.at[i, f'de_{d}_score']:.2f}",
                "DeepEval reason": reason[:160],
            })
    sections.append(f"## Where they disagree ({len(dis_rows)})\n")
    sections.append(_md_table(pd.DataFrame(dis_rows)) if dis_rows else "No disagreements.")
    sections.append("\nRead the LangSmith judge's reasoning for these in the experiment, then decide who was right.\n")

    # 3. Judges vs human
    if HUMAN_LABELS.exists():
        human = pd.read_csv(HUMAN_LABELS, dtype={"id": str}).set_index("id")
        h_rows = []
        for h_col, l, d in HUMAN_PAIRS:
            if h_col not in human or human[h_col].isna().all():
                continue
            h = pd.to_numeric(human[h_col], errors="coerce").reindex(merged.index).astype("Int64")
            for tool, col in (("LangSmith", f"ls_{l}"), ("DeepEval", f"de_{d}")):
                row = _agreement_row(h_col.replace("human_", "").capitalize(), h, merged[col], "Human", "Judge")
                h_rows.append({"Metric": row.pop("Metric"), "Judge": tool, **row})
        if h_rows:
            sections += ["## Judges vs your labels\n", _md_table(pd.DataFrame(h_rows)),
                         "\nThe judge with higher agreement and kappa against your labels is the one to trust "
                         "for that metric.\n"]
    else:
        sections.append("## Judges vs your labels\n\nNo human labels yet. Run:  python run_eval.py label-template\n")

    # Save
    report = "\n".join(sections)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "report.md").write_text(report, encoding="utf-8")
    merged.drop(columns=[c for c in merged.columns if c.endswith("_reason")]).to_csv(
        RESULTS_DIR / "comparison.csv", index_label="id")
    print(report)
    print(f"\nSaved {RESULTS_DIR / 'report.md'} and {RESULTS_DIR / 'comparison.csv'}")
    return report

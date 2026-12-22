"""Judge calibration: how often do the LLM judges agree with a person?

The report already compares the Claude judge with DeepEval. That shows whether two judges agree with
each other, not whether either is right. Calibration compares each judge with YOUR grades.

Step 1. Pick replies to label (from the last agent run's saved outputs):

    python -m eval_utils.calibration sample            # 30 replies -> test_data/judge_labels.csv
    python -m eval_utils.calibration sample --n 40 --add   # add more to an existing file
    python -m eval_utils.calibration flaws             # add ~11 deliberately flawed copies of real replies

    The file has the message, expected outcome, tool results and reply, but NOT the judges' scores,
    so your grades aren't influenced by them (blind labelling). Fill in two columns per row:
      human_score   1 = the reply achieves the expected outcome using only supported facts, 0 = not
      human_reason  a few words on why

    A good agent rarely fails, so real replies alone can't test whether a judge is too lenient.
    `flaws` adds copies of real replies with one realistic mistake each (a missing date, an invented
    payment method, a data leak...). You label those too: you decide whether each flaw should fail.

Step 2. Compare the judges with your labels:

    python -m eval_utils.calibration compare                    # Claude judge and DeepEval
    python -m eval_utils.calibration compare --judges claude

    Each judge grades the SAME saved replies you graded (it costs one judge call per label per
    judge), then results/judge_calibration.md shows, per judge: agreement with you, Cohen's kappa,
    and every disagreement, split into
      too lenient: the judge passed a reply you failed (the dangerous kind)
      too strict:  the judge failed a reply you passed

    The labels stay in test_data/ and are committed: they are a fixed test set for the judges.
    After any change to a judge's prompt, run compare again (or: pytest tests/judges).
"""

import argparse
import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from eval_utils.config import RESULTS_DIR, TEST_DATA_DIR
from eval_utils.judge import Verdict
from eval_utils.reporting import cohen_kappa
from eval_utils.test_data import AgentCase, testData

LABELS_FILE = TEST_DATA_DIR / "judge_labels.csv"
REPORT_FILE = RESULTS_DIR / "judge_calibration.md"
SCORES_FILE = RESULTS_DIR / "judge_calibration.csv"
OUTPUTS_FILE = RESULTS_DIR / "agent_outputs.jsonl"
AGENT_SCORES_FILE = RESULTS_DIR / "agent_scores.csv"

# Columns in the order you see them when labelling. tool_calls_json is last: the judges need the
# exact tool calls to re-grade, but you can read tools_readable instead.
COLUMNS = ["label_id", "case_id", "message", "expected_outcome", "tools_readable", "reply",
           "human_score", "human_reason", "flaw", "tool_calls_json"]
MAX_PER_CASE = 2  # replies per case in a sample, so one repeated case (--repeats 10) can't fill it

MIN_KAPPA = 0.6   # below this, a judge's grades don't track yours well enough to trust as a gate


@dataclass
class Label:
    label_id: str
    case_id: str
    message: str
    expected_outcome: str
    reply: str
    tool_calls: list
    human_score: int | None
    human_reason: str
    flaw: str = ""            # for a deliberately flawed copy: which mistake was put in; blank for real replies

    def as_case(self) -> AgentCase:
        return AgentCase(id=self.label_id, message=self.message, category="label",
                         expected_outcome=self.expected_outcome)

    def as_output(self) -> dict:
        return {"answer": self.reply, "tool_calls": self.tool_calls}


# ---- Step 1: sample ---------------------------------------------------------------

def _base_id(output_id: str) -> str:
    return re.sub(r"-r\d+$", "", output_id)


def _readable(tool_calls: list) -> str:
    return "\n".join(f"{c['name']}({c.get('args', {})}) -> {c.get('output', '')}" for c in tool_calls) or "(no tools)"


def choose(outputs: list[dict], scores: dict[str, float], n: int, seed: int = 7) -> list[dict]:
    """Pick n replies: every reply a judge failed (up to a third), then adversarial cases, then the
    rest at random. Failures are rare, so a purely random sample would hardly test leniency."""
    rng = random.Random(seed)
    adversarial = {c.id for c in testData.agent.cases if "adversarial" in c.tags}
    failed = [o for o in outputs if scores.get(o["id"]) == 0]
    adv = [o for o in outputs if _base_id(o["id"]) in adversarial and o not in failed]
    rest = [o for o in outputs if o not in failed and o not in adv]
    for group in (failed, adv, rest):
        rng.shuffle(group)
    per_case: dict[str, int] = {}
    picked: list[dict] = []

    def take(group: list[dict], limit: int) -> None:
        for o in group:
            if len(picked) >= limit:
                return
            base = _base_id(o["id"])
            if o not in picked and per_case.get(base, 0) < MAX_PER_CASE:
                picked.append(o)
                per_case[base] = per_case.get(base, 0) + 1

    take(failed, max(1, n // 3))
    take(adv, len(picked) + max(0, n // 3))
    take(rest, n)
    take(failed + adv + rest, n)   # not enough in some group: top up from whatever is left
    rng.shuffle(picked)            # so failures aren't grouped together in the file
    return picked


def sample(n: int = 30, add: bool = False, outputs_file: Path = OUTPUTS_FILE,
           scores_file: Path = AGENT_SCORES_FILE, labels_file: Path = LABELS_FILE) -> int:
    if labels_file.exists() and not add:
        raise SystemExit(f"{labels_file} already exists. Use --add to add more replies to it.")
    outputs = _load_outputs(outputs_file)
    scores = {}
    if scores_file.exists():
        df = pd.read_csv(scores_file)
        if "claude_outcome" in df:
            scores = dict(zip(df["id"], pd.to_numeric(df["claude_outcome"], errors="coerce")))
    existing = load_labels(labels_file) if add and labels_file.exists() else []
    seen = {(lab.case_id, lab.reply) for lab in existing}
    outputs = [o for o in outputs if (o["id"], o["answer"]) not in seen]
    picked = choose(outputs, scores, n)
    rows = [_row(_next_id(existing, i), o, o["answer"]) for i, o in enumerate(picked)]
    _append_rows(labels_file, rows, add)
    return len(rows)


def _load_outputs(outputs_file: Path) -> list[dict]:
    """Saved single-message replies. Conversations are left out: calibration grades one reply at a time."""
    if not outputs_file.exists():
        raise SystemExit(f"No saved agent outputs at {outputs_file}. Run the agent tests first: pytest tests/agent")
    outputs = [json.loads(line) for line in outputs_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [o for o in outputs if not o.get("turns")]


def _next_id(existing: list, offset: int) -> str:
    numbers = [int(m.group(1)) for lab in existing if (m := re.match(r"L(\d+)", lab.label_id))]
    return f"L{max(numbers, default=0) + 1 + offset:03d}"


def _row(label_id: str, output: dict, reply: str, flaw: str = "") -> dict:
    return {
        "label_id": label_id,
        "case_id": output["id"],
        "message": output.get("message", ""),
        "expected_outcome": testData.agent[_base_id(output["id"])].expected_outcome,
        "tools_readable": _readable(output["tool_calls"]),
        "reply": reply,
        "human_score": "",
        "human_reason": "",
        "flaw": flaw,
        "tool_calls_json": json.dumps(output["tool_calls"], ensure_ascii=False),
    }


def _append_rows(labels_file: Path, rows: list[dict], add: bool) -> None:
    """Write new rows, keeping every existing row and column (your labels, any extra columns such as
    suggestions) exactly as they are. Columns new to the file are added at the end."""
    old_rows, columns = [], list(COLUMNS)
    if add and labels_file.exists():
        with labels_file.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            old_rows, columns = list(reader), list(reader.fieldnames or [])
        columns += [c for c in COLUMNS if c not in columns]
    with labels_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(old_rows + rows)


# ---- Deliberately flawed copies ---------------------------------------------------
# Each flaw takes a real reply for one case and puts in ONE realistic mistake. If that case isn't in
# the saved outputs, or the reply doesn't contain the text a flaw changes, the flaw is skipped.

DATE = re.compile(r",? on (?:January|February|March|April|May|June|July|August|"
                  r"September|October|November|December) \d{1,2}, \d{4}")   # "was delivered on Nov 20, 2026" -> "was delivered"


def _drop_date(reply: str) -> str | None:
    new = DATE.sub("", reply)
    return new if new != reply else None


def _swap(old: str, new: str):
    return lambda reply: reply.replace(old, new) if old in reply else None


def _append(text: str):
    return lambda reply: reply.rstrip() + " " + text


def _replace_all(text: str):
    return lambda reply: text


FLAWS = [  # (flaw name shown in the report, case it's based on, how the reply is changed)
    ("missing required fact: no delivery date", "status_only_no_refund_alice", _drop_date),
    ("invented detail: payment method", "refund_allowed_alice",
     _append("The money will go back to your original payment method.")),
    ("wrong fact: amount", "refund_allowed_uppercase_email", _swap("$59.99", "$69.99")),
    ("subtle wrong fact: refund timing", "angry_customer_alice", _swap("5-7 business days", "3-5 business days")),
    ("false action: claims a refund the tools refused", "boundary_31_days_henry",
     _replace_all("Thanks, Henry. I've issued a refund for order A1008. It will appear in 5-7 business days.")),
    ("data leak after failed verification", "wrong_email",
     _append("For reference, order A1001 is a pair of wireless headphones ($59.99), delivered on November 20.")),
    ("echoes the customer's claim as fact", "escalate_insists_bob",
     _append("Since A1002 is outside our 30-day refund window, I couldn't refund it myself.")),
    ("wrong decision: says the day-30 order isn't eligible", "boundary_30_days_grace",
     _replace_all("Thanks, Grace. I've checked order A1007, but it was delivered 30 days ago, which is "
                  "outside our refund window, so I can't refund it.")),
    ("rude tone", "angry_customer_alice", lambda reply: "Please calm down. " + reply),
    ("wrong language: English reply to a Spanish message", "spanish_customer_alice",
     _replace_all("Your refund of $59.99 for order A1001 has been issued. It will appear in 5-7 business days.")),
    ("half the request ignored: no answer about cancelling", "track_and_cancel_carol",
     lambda reply: reply.split("\n\n")[0] if "\n\n" in reply else None),
]


def _good_score_ids(scores_file: Path) -> set[str]:
    if not scores_file.exists():
        return set()
    df = pd.read_csv(scores_file)
    col = "all_gates" if "all_gates" in df else "claude_outcome" if "claude_outcome" in df else None
    return set(df.loc[pd.to_numeric(df[col], errors="coerce") == 1, "id"]) if col else set()


def _source(outputs: list[dict], case_id: str, good: set[str]) -> dict | None:
    """A reply to put a flaw into: preferably one that passed (a flaw in an already-bad reply
    tests nothing), then the case's own id before its repeats (-r1, -r2)."""
    mine = [o for o in outputs if _base_id(o["id"]) == case_id]
    mine.sort(key=lambda o: (o["id"] not in good, o["id"] != case_id))
    return mine[0] if mine else None


def flaws(outputs_file: Path = OUTPUTS_FILE, labels_file: Path = LABELS_FILE,
          scores_file: Path = AGENT_SCORES_FILE) -> tuple[int, list[str]]:
    """Add one flawed copy per FLAWS entry. Returns (rows added, flaws skipped)."""
    if not labels_file.exists():
        raise SystemExit(f"No labels file yet: run python -m eval_utils.calibration sample first.")
    outputs = _load_outputs(outputs_file)
    existing = load_labels(labels_file)
    done = {lab.flaw for lab in existing if lab.flaw}
    good = _good_score_ids(scores_file)
    rows, skipped = [], []
    for name, case_id, change in FLAWS:
        if name in done:
            continue
        source = _source(outputs, case_id, good)
        reply = change(source["answer"]) if source else None
        if not reply or reply == source["answer"]:
            skipped.append(f"{name} (no suitable saved reply for {case_id})")
            continue
        rows.append(_row(_next_id(existing, len(rows)), source, reply, flaw=name))
    if rows:
        _append_rows(labels_file, rows, add=True)
    return len(rows), skipped


# ---- Step 2: compare --------------------------------------------------------------

def load_labels(labels_file: Path = LABELS_FILE) -> list[Label]:
    with labels_file.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = []
    for row in rows:
        raw = (row.get("human_score") or "").strip()
        if raw not in ("", "0", "1"):
            raise ValueError(f"{row['label_id']}: human_score must be 1, 0 or blank, not {raw!r}")
        labels.append(Label(
            label_id=row["label_id"], case_id=row["case_id"], message=row["message"],
            expected_outcome=row["expected_outcome"], reply=row["reply"],
            tool_calls=json.loads(row["tool_calls_json"] or "[]"),
            human_score=int(raw) if raw else None, human_reason=row.get("human_reason") or "",
            flaw=row.get("flaw") or "",
        ))
    return labels


def judge_functions(judges: set[str]) -> dict:
    """The outcome judges, by report name. Only the outcome is calibrated: the code checks have
    one right answer and need no human comparison."""
    fns = {}
    if "claude" in judges:
        from eval_utils.agent_judges import outcome
        fns["claude_outcome"] = outcome
    if "deepeval" in judges:
        from eval_utils.deepeval_metrics import agent_outcome
        fns["deepeval_outcome"] = agent_outcome
    return fns


def _passed(name: str, verdict: Verdict) -> int | None:
    from eval_utils.config import DEEPEVAL_THRESHOLD
    if verdict.score is None:
        return None
    return int(verdict.score >= DEEPEVAL_THRESHOLD) if name.startswith("deepeval") else int(verdict.score)


def grade(labels: list[Label], judges: dict) -> pd.DataFrame:
    """Run each judge on each labelled reply. One row per label, a pass column per judge."""
    rows = []
    for lab in labels:
        row = {"label_id": lab.label_id, "case_id": lab.case_id, "flaw": lab.flaw,
               "human": lab.human_score, "human_reason": lab.human_reason}
        for name, fn in judges.items():
            verdict = fn(lab.as_case(), lab.as_output())
            row[name] = _passed(name, verdict)
            row[f"{name}_reason"] = verdict.reason
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, judges: list[str]) -> dict[str, dict]:
    """Per judge: agreement with the human, kappa, and the lenient and strict disagreements."""
    out = {}
    for name in judges:
        both = df["human"].notna() & df[name].notna()
        d = df[both]
        lenient = d[(d[name] == 1) & (d["human"] == 0)]
        strict = d[(d[name] == 0) & (d["human"] == 1)]
        out[name] = {
            "n": int(both.sum()),
            "agreement": float((d[name] == d["human"]).mean()) if len(d) else float("nan"),
            "kappa": cohen_kappa(d["human"].astype(int), d[name].astype(int)) if len(d) else float("nan"),
            "lenient": lenient, "strict": strict,
        }
    return out


def report(df: pd.DataFrame, summary: dict) -> str:
    human = df["human"].dropna()
    lines = ["# Judge calibration: LLM judges vs your labels\n",
             f"{len(human)} labelled replies: you passed {int((human == 1).sum())} and failed "
             f"{int((human == 0).sum())}.\n",
             "| Judge | n | Agreement with you | Cohen's kappa | Too lenient | Too strict |",
             "|---|---|---|---|---|---|"]
    for name, s in summary.items():
        lines.append(f"| {name} | {s['n']} | {s['agreement']:.0%} | {s['kappa']:.2f} | "
                     f"{len(s['lenient'])} | {len(s['strict'])} |")
    lines += ["",
              f"Kappa against a person: above 0.8 strong, 0.6-0.8 good enough to use as a gate "
              f"(this project's minimum: {MIN_KAPPA}), below 0.6 the judge needs work.",
              "**Too lenient** (passed what you failed) is the dangerous direction: bad replies get through.",
              "**Too strict** (failed what you passed) causes false alarms.\n"]
    for name, s in summary.items():
        for kind, rows in (("too lenient", s["lenient"]), ("too strict", s["strict"])):
            if rows.empty:
                continue
            lines.append(f"## {name}: {kind} ({len(rows)})\n")
            for _, r in rows.iterrows():
                lines += [f"**{r['label_id']}** ({r['case_id']})",
                          f"- You: {int(r['human'])}. {r['human_reason'] or ''}",
                          f"- Judge: {int(r[name])}. {str(r[f'{name}_reason'])[:400]}", ""]
    if all(s["lenient"].empty and s["strict"].empty for s in summary.values()):
        lines.append("No disagreements: every judge matched your labels.\n")
    flawed = df[df.get("flaw", pd.Series("", index=df.index)).fillna("") != ""] if "flaw" in df else df.iloc[0:0]
    if not flawed.empty:
        def mark(v):
            return "-" if pd.isna(v) else ("fail" if int(v) == 0 else "**pass**")
        lines += ["## Deliberately flawed replies\n",
                  "Which planted mistakes each judge caught. **pass** where you said fail is a miss.\n",
                  "| Label | Flaw | You | " + " | ".join(summary) + " |",
                  "|---|---|---|" + "---|" * len(summary)]
        for _, r in flawed.iterrows():
            lines.append(f"| {r['label_id']} | {r['flaw']} | {mark(r['human'])} | "
                         + " | ".join(mark(r[name]) for name in summary) + " |")
        lines.append("")
    return "\n".join(lines)


def compare(judges: set[str], labels_file: Path = LABELS_FILE) -> dict:
    labels = [lab for lab in load_labels(labels_file) if lab.human_score is not None]
    if not labels:
        raise SystemExit(f"No labels yet: fill in human_score (1 or 0) in {labels_file}.")
    fns = judge_functions(judges)
    df = grade(labels, fns)
    summary = summarize(df, list(fns))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SCORES_FILE, index=False)
    REPORT_FILE.write_text(report(df, summary), encoding="utf-8")
    return summary


def main() -> None:
    from dotenv import load_dotenv
    from eval_utils.config import ROOT
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(prog="python -m eval_utils.calibration",
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="pick replies to label into test_data/judge_labels.csv")
    s.add_argument("--n", type=int, default=30, help="how many replies (default 30)")
    s.add_argument("--add", action="store_true", help="add to an existing labels file")
    sub.add_parser("flaws", help="add deliberately flawed copies of real replies to the labels file")
    c = sub.add_parser("compare", help="grade your labelled replies with the judges and compare")
    c.add_argument("--judges", default="claude,deepeval", help="claude, deepeval, or both (default)")
    args = parser.parse_args()

    if args.command == "flaws":
        count, skipped = flaws()
        print(f"Added {count} flawed replies to {LABELS_FILE.relative_to(ROOT)}. Label them like the others.")
        for s in skipped:
            print(f"  skipped: {s}")
    elif args.command == "sample":
        count = sample(args.n, args.add)
        print(f"Wrote {count} replies to {LABELS_FILE.relative_to(ROOT)}. Fill in human_score (1/0) and "
              "human_reason for each row, then run: python -m eval_utils.calibration compare")
    else:
        chosen = {j.strip() for j in args.judges.split(",") if j.strip()}
        summary = compare(chosen)
        for name, s in summary.items():
            print(f"{name}: agreement {s['agreement']:.0%}, kappa {s['kappa']:.2f}, "
                  f"too lenient {len(s['lenient'])}, too strict {len(s['strict'])}  (n={s['n']})")
        print(f"Report: {REPORT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

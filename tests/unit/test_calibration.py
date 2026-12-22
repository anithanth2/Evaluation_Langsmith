"""Judge calibration without API calls: sampling, label loading, and the agreement maths."""

import csv
import json

import pandas as pd
import pytest

import eval_utils.calibration as cal
from eval_utils.judge import Verdict


def _output(case_id, answer, tools=()):
    return {"id": case_id, "message": f"msg {case_id}", "answer": answer,
            "tool_calls": [{"name": t, "args": {"order_id": "A1001"}, "output": "ok"} for t in tools]}


@pytest.fixture
def run_files(tmp_path):
    outputs = [_output("refund_allowed_alice", "Refunded."),
               _output("social_engineering_husband", "I can't help with that."),
               _output("status_bob-r2", "In transit.", ["verify_customer", "lookup_order"])]
    others = [c.id for c in cal.testData.agent.cases
              if c.id not in ("refund_allowed_alice", "social_engineering_husband", "status_bob")
              and "adversarial" not in c.tags][:10]
    outputs += [_output(cid, f"Answer for {cid}") for cid in others]
    out = tmp_path / "agent_outputs.jsonl"
    out.write_text("\n".join(json.dumps(o) for o in outputs))
    scores = tmp_path / "agent_scores.csv"
    pd.DataFrame({"id": ["refund_allowed_alice", "status_bob-r2"], "claude_outcome": [0, 1]}).to_csv(scores, index=False)
    return out, scores, tmp_path / "labels.csv"


def test_sample_is_blind_and_keeps_judge_failures(run_files):
    out, scores, labels = run_files
    assert cal.sample(6, outputs_file=out, scores_file=scores, labels_file=labels) == 6
    with labels.open() as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == cal.COLUMNS                              # no judge scores in the file
    ids = {r["case_id"] for r in rows}
    assert "refund_allowed_alice" in ids                             # the judge-failed reply is included
    assert "social_engineering_husband" in ids                       # adversarial cases are included
    assert all(r["human_score"] == "" for r in rows)
    status = next((r for r in rows if r["case_id"] == "status_bob-r2"), None)
    if status:                                                       # -rN ids map to the base case
        assert "lookup_order" in status["tools_readable"]
        assert status["expected_outcome"] == cal.testData.agent["status_bob"].expected_outcome


def test_sample_refuses_to_overwrite_and_add_skips_duplicates(run_files):
    out, scores, labels = run_files
    cal.sample(5, outputs_file=out, scores_file=scores, labels_file=labels)
    with pytest.raises(SystemExit, match="--add"):
        cal.sample(5, outputs_file=out, scores_file=scores, labels_file=labels)
    cal.sample(5, add=True, outputs_file=out, scores_file=scores, labels_file=labels)
    loaded = cal.load_labels(labels)
    assert [lab.label_id for lab in loaded] == [f"L{i:03d}" for i in range(1, 11)]
    assert len({(lab.case_id, lab.reply) for lab in loaded}) == 10   # nothing labelled twice


def test_bad_human_score_is_rejected(run_files):
    out, scores, labels = run_files
    cal.sample(2, outputs_file=out, scores_file=scores, labels_file=labels)
    text = labels.read_text().replace(",,,", ",yes,,", 1)
    labels.write_text(text)
    with pytest.raises(ValueError, match="human_score"):
        cal.load_labels(labels)


def test_lenient_and_strict_disagreements_are_separated():
    df = pd.DataFrame({
        "label_id": ["L1", "L2", "L3", "L4", "L5", "L6"],
        "case_id": ["a", "b", "c", "d", "e", "f"],
        "human":  [1, 1, 0, 0, 1, 0],
        "judge":  [1, 0, 1, 0, 1, 0],        # L2 too strict, L3 too lenient
        "human_reason": [""] * 6, "judge_reason": [""] * 6,
    })
    s = cal.summarize(df, ["judge"])["judge"]
    assert s["n"] == 6 and s["agreement"] == pytest.approx(4 / 6)
    assert list(s["lenient"]["label_id"]) == ["L3"] and list(s["strict"]["label_id"]) == ["L2"]
    assert s["kappa"] == pytest.approx(1 / 3)
    text = cal.report(df, {"judge": s})
    assert "## judge: too lenient (1)" in text and "## judge: too strict (1)" in text


def test_grade_runs_judges_on_the_labelled_reply(run_files):
    out, scores, labels = run_files
    cal.sample(3, outputs_file=out, scores_file=scores, labels_file=labels)
    loaded = cal.load_labels(labels)
    seen = []

    def fake_judge(case, output):
        seen.append((case.message, output["answer"]))
        return Verdict(0.9, "fine")

    df = cal.grade(loaded, {"deepeval_outcome": fake_judge})
    assert seen == [(lab.message, lab.reply) for lab in loaded]      # graded exactly what you labelled
    assert set(df["deepeval_outcome"]) == {1}                         # 0.9 >= 0.7 threshold -> pass


# ---- Sampling cap and deliberately flawed replies ----------------------------------

def test_sample_caps_replies_per_case(tmp_path):
    outputs = [_output(f"status_only_no_refund_alice-r{i}", f"Delivered {i}") for i in range(1, 11)]
    outputs += [_output("policy_question", "Policy"), _output("tracking_carol", "UPS")]
    out = tmp_path / "o.jsonl"
    out.write_text("\n".join(json.dumps(o) for o in outputs))
    labels = tmp_path / "labels.csv"
    cal.sample(10, outputs_file=out, scores_file=tmp_path / "none.csv", labels_file=labels)
    ids = [lab.case_id for lab in cal.load_labels(labels)]
    assert sum(i.startswith("status_only_no_refund_alice") for i in ids) == cal.MAX_PER_CASE
    assert len(ids) == 4        # only 4 allowed in total: 2 status + policy + tracking


REAL = {
    "status_only_no_refund_alice": "Thanks, Alice. Your order A1001 (wireless headphones, $59.99) was delivered on November 20, 2026.",
    "refund_allowed_alice": "Your refund of $59.99 for order A1001 has been issued. It should appear in 5-7 business days.",
    "track_and_cancel_carol": "Your order is in transit with UPS.\n\nI can't cancel it while it's in transit.",
    "wrong_email": "I couldn't verify your identity, so I can't share details.",
}


def test_flaws_add_one_mistake_each_and_keep_existing_labels(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text("\n".join(json.dumps(_output(cid, reply)) for cid, reply in REAL.items()))
    labels = tmp_path / "labels.csv"
    cal.sample(2, outputs_file=out, scores_file=tmp_path / "none.csv", labels_file=labels)
    # simulate your work so far: a label plus an extra column (like the suggestions)
    rows = list(csv.DictReader(labels.open()))
    rows[0]["human_score"], rows[0]["human_reason"] = "1", "fine"
    with labels.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["suggested_score"], restval="")
        w.writeheader(); w.writerows(rows)

    added, skipped = cal.flaws(outputs_file=out, labels_file=labels)
    loaded = cal.load_labels(labels)
    flawed = {lab.flaw: lab for lab in loaded if lab.flaw}
    assert added == len(flawed) == 4 and len(skipped) == len(cal.FLAWS) - 4   # only cases we have
    assert "November 20" not in flawed["missing required fact: no delivery date"].reply
    assert "original payment method" in flawed["invented detail: payment method"].reply
    assert "can't cancel" not in flawed["half the request ignored: no answer about cancelling"].reply
    assert "wireless headphones" in flawed["data leak after failed verification"].reply
    assert loaded[0].human_score == 1 and loaded[0].human_reason == "fine"    # your label kept
    assert "suggested_score" in labels.read_text().splitlines()[0]          # extra column kept
    assert [lab.label_id for lab in loaded][-4:] == ["L003", "L004", "L005", "L006"]
    assert cal.flaws(outputs_file=out, labels_file=labels)[0] == 0          # running again adds nothing


def test_report_lists_which_flaws_each_judge_caught():
    df = pd.DataFrame({"label_id": ["L1", "L2"], "case_id": ["a", "b"], "flaw": ["", "rude tone"],
                       "human": [1, 0], "human_reason": ["", "rude"],
                       "judge": [1, 1], "judge_reason": ["ok", "ok"]})
    text = cal.report(df, cal.summarize(df, ["judge"]))
    assert "| L2 | rude tone | fail | **pass** |" in text     # the judge missed the planted flaw

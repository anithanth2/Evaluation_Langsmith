"""Do the LLM judges still agree with your labels? A regression test for the judges themselves.

Runs each outcome judge on the replies in test_data/judge_labels.csv (graded by you) and fails if a
judge's Cohen's kappa against your grades drops below MIN_KAPPA. Run it after changing a judge prompt:

    pytest tests/judges                    # Claude judge and DeepEval
    pytest tests/judges --judges claude

Skipped until judge_labels.csv exists with at least one human_score filled in
(python -m eval_utils.calibration sample, then label). Full report: results/judge_calibration.md
"""

import pytest

from eval_utils.calibration import LABELS_FILE, MIN_KAPPA, REPORT_FILE, compare, load_labels

pytestmark = [pytest.mark.llm, pytest.mark.judges]


@pytest.fixture(scope="module")
def calibration(judges):
    if not LABELS_FILE.exists():
        pytest.skip("No labels yet: run python -m eval_utils.calibration sample, then fill in human_score")
    if not any(lab.human_score is not None for lab in load_labels()):
        pytest.skip(f"No human_score filled in yet in {LABELS_FILE.name}")
    if not judges:
        pytest.skip("--judges none: no LLM judges to calibrate")
    return compare(judges)


@pytest.mark.parametrize("judge", ["claude_outcome", "deepeval_outcome"])
def test_judge_agrees_with_human_labels(judge, calibration):
    if judge not in calibration:
        pytest.skip(f"{judge} not selected with --judges")
    s = calibration[judge]
    assert s["kappa"] >= MIN_KAPPA, (
        f"{judge}: kappa {s['kappa']:.2f} against your labels (minimum {MIN_KAPPA}); agreement "
        f"{s['agreement']:.0%}, too lenient {len(s['lenient'])}, too strict {len(s['strict'])}. "
        f"See {REPORT_FILE}")

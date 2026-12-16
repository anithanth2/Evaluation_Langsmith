"""One place for every setting the evaluation framework uses."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# The golden dataset: questions, reference answers, category, source page.
GOLDEN_CSV = DATA_DIR / "golden_dataset.csv"

# Saved app outputs (answer + contexts per question). Every tool scores this file,
# so all three see exactly the same answers and the comparison is fair.
OUTPUTS_JSONL = RESULTS_DIR / "outputs.jsonl"

# Name of the dataset in LangSmith.
LANGSMITH_DATASET = "langsmith-docs-rag-golden"

# The judge model grades the app's answers. It is deliberately a different, stronger
# model than the app's (claude-haiku-5-5): a model grading its own output tends to be lenient.
JUDGE_MODEL = "claude-sonnet-5-5"

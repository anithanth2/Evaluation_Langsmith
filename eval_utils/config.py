"""One place for every setting the framework uses."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_DATA_DIR = ROOT / "test_data"
RESULTS_DIR = ROOT / "results"
RESOURCES_DIR = ROOT / "resources"

# The judge grades the apps' answers. It is a different, stronger model than the
# apps use (Claude Haiku): a model grading its own output tends to be lenient.
JUDGE_MODEL = "claude-sonnet-5-5"

# DeepEval scores 0 to 1; a score at or above this counts as a pass.
DEEPEVAL_THRESHOLD = 0.7

# Judges the tests run unless --judges says otherwise.
DEFAULT_JUDGES = ("claude", "deepeval")

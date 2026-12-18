"""Run the app once per golden question and save every output to a JSONL file."""

import json
import time
from pathlib import Path

from evals.adapter import Predictor, predict
from evals.config import OUTPUTS_JSONL
from evals.dataset import GoldenExample


def generate_outputs(
    examples: list[GoldenExample],
    predictor: Predictor = predict,
    out_path: Path = OUTPUTS_JSONL,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for i, ex in enumerate(examples, start=1):
            start = time.perf_counter()
            try:
                pred = predictor(ex.question)
                error = ""
            except Exception as exc:  # keep going: one failure shouldn't lose the whole run
                pred, error = {"answer": "", "contexts": []}, f"{type(exc).__name__}: {exc}"
            record = {
                "id": ex.id,
                "question": ex.question,
                "reference_answer": ex.reference_answer,
                "category": ex.category,
                "answer": pred["answer"],
                "contexts": pred["contexts"],
                "latency_s": round(time.perf_counter() - start, 2),
                "error": error,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            status = "ERROR " + error if error else f"{record['latency_s']}s"
            print(f"[{i}/{len(examples)}] {ex.id}: {status}")
    print(f"\nSaved {len(examples)} outputs to {out_path}")
    return out_path


def load_outputs(path: Path = OUTPUTS_JSONL) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run:  python run_eval.py generate")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

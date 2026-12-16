"""LangSmith plug-in: score the saved outputs with Claude-as-judge evaluators.

Each evaluator returns a LangSmith feedback dict: {"key", "score", "comment"}.
A score of None means "not applicable" (for example, retrieval quality on a
question the docs can't answer) and is left out of averages.

The target does NOT call the RAG app again: it looks up the answer saved by
`python run_eval.py generate`, so LangSmith, DeepEval and Ragas all score the same answers.
"""

import re
from typing import Callable

import pandas as pd

from evals.config import JUDGE_MODEL, LANGSMITH_DATASET, OUTPUTS_JSONL, RESULTS_DIR
from evals.generate import load_outputs
from evals.judge import judge

MAX_SENTENCES = 3          # the app's prompt asks for three sentences at most
UNANSWERABLE = "unanswerable"


def _fmt_contexts(contexts: list[str]) -> str:
    return "\n\n".join(f"[Chunk {i}]\n{c}" for i, c in enumerate(contexts, start=1)) or "(no chunks retrieved)"


# ---- Evaluators --------------------------------------------------------------
# Signature: LangSmith passes inputs, outputs and reference_outputs by name.

def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Does the answer match the reference answer? (needs a reference, so offline only)"""
    unanswerable = outputs.get("category") == UNANSWERABLE
    rule = (
        "The docs do not contain this information. Score 1 only if the answer clearly says it "
        "does not know or that the information is not available. Score 0 if it attempts an answer."
        if unanswerable else
        "Score 1 if the answer contains the key facts of the reference answer and does not contradict it. "
        "Extra correct detail is fine. Score 0 if a key fact is missing or wrong, or if it says it doesn't know."
    )
    score, reason = judge(
        f"Grading rule: {rule}\n\nQuestion: {inputs['question']}\n\n"
        f"Reference answer: {reference_outputs['answer']}\n\nAnswer to grade: {outputs['answer']}"
    )
    return {"key": "correctness", "score": score, "comment": reason}


def groundedness(inputs: dict, outputs: dict) -> dict:
    """Is every claim in the answer supported by the retrieved chunks? (catches hallucination)"""
    score, reason = judge(
        "Grading rule: Score 1 if every factual claim in the answer is supported by the retrieved chunks. "
        "Score 0 if any claim is not supported by them, even if it happens to be true. "
        "An answer that only says it doesn't know counts as grounded (score 1).\n\n"
        f"Retrieved chunks:\n{_fmt_contexts(outputs['contexts'])}\n\nAnswer to grade: {outputs['answer']}"
    )
    return {"key": "groundedness", "score": score, "comment": reason}


def answer_relevance(inputs: dict, outputs: dict) -> dict:
    """Does the answer address the question that was asked?"""
    if outputs.get("category") == UNANSWERABLE:
        return {"key": "answer_relevance", "score": None, "comment": "Not applicable: unanswerable question"}
    score, reason = judge(
        "Grading rule: Score 1 if the answer directly addresses the question that was asked. "
        "Score 0 if it is off-topic, answers a different question, or only says it doesn't know.\n\n"
        f"Question: {inputs['question']}\n\nAnswer to grade: {outputs['answer']}"
    )
    return {"key": "answer_relevance", "score": score, "comment": reason}


def retrieval_relevance(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Did retrieval find the information needed? (a retrieval score, not an answer score)"""
    if outputs.get("category") == UNANSWERABLE:
        return {"key": "retrieval_relevance", "score": None, "comment": "Not applicable: unanswerable question"}
    score, reason = judge(
        "Grading rule: Score 1 if the retrieved chunks together contain the information needed to give "
        "the reference answer. Score 0 if key information is missing from the chunks.\n\n"
        f"Question: {inputs['question']}\n\nReference answer: {reference_outputs['answer']}\n\n"
        f"Retrieved chunks:\n{_fmt_contexts(outputs['contexts'])}"
    )
    return {"key": "retrieval_relevance", "score": score, "comment": reason}


def conciseness(outputs: dict) -> dict:
    """Code check, no LLM: is the answer within the 3-sentence limit the prompt sets?"""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", outputs["answer"].strip()) if s]
    n = len(sentences)
    return {"key": "conciseness", "score": int(n <= MAX_SENTENCES), "comment": f"{n} sentence(s)"}


EVALUATORS: list[Callable] = [correctness, groundedness, answer_relevance, retrieval_relevance, conciseness]


# ---- Target: serve the saved outputs -----------------------------------------

def make_cached_target(outputs_path=OUTPUTS_JSONL) -> Callable[[dict], dict]:
    by_question = {r["question"]: r for r in load_outputs(outputs_path)}

    def target(inputs: dict) -> dict:
        record = by_question.get(inputs["question"])
        if record is None:
            raise KeyError(f"No saved output for: {inputs['question']!r}. Re-run: python run_eval.py generate")
        return {k: record[k] for k in ("id", "answer", "contexts", "category")}

    return target


# ---- Run ---------------------------------------------------------------------

def run_langsmith_eval(experiment_prefix: str = "rag-v1", limit: int = 0) -> pd.DataFrame:
    from langsmith import Client

    client = Client()
    data = client.list_examples(dataset_name=LANGSMITH_DATASET, limit=limit or None)
    results = client.evaluate(
        make_cached_target(),
        data=data,
        evaluators=EVALUATORS,
        experiment_prefix=experiment_prefix,
        metadata={"judge_model": JUDGE_MODEL, "outputs_file": OUTPUTS_JSONL.name},
        max_concurrency=4,
    )

    df = results.to_pandas()
    scores = df[["outputs.id", "outputs.category"] + [c for c in df.columns if c.startswith("feedback.")]].copy()
    scores.columns = [c.replace("outputs.", "").replace("feedback.", "") for c in scores.columns]
    scores = scores.sort_values("id")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "langsmith_scores.csv"
    scores.to_csv(out, index=False)

    print("\nAverage scores (n/a excluded):")
    print(scores.drop(columns=["id", "category"]).mean(numeric_only=True).round(2).to_string())
    print(f"\nPer-question scores saved to {out}")
    print("Full results with the judge's reasoning: LangSmith > Datasets & Experiments > "
          f"{LANGSMITH_DATASET} > the newest '{experiment_prefix}' experiment")
    return scores

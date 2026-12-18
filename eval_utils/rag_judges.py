"""Claude-judge evaluators for the RAG app. Each returns a Verdict.

`output` is the app's result: {"answer": str, "contexts": [str, ...]}.
"""

import re

from eval_utils.judge import NOT_APPLICABLE, Verdict, judge
from eval_utils.test_data import RagCase

MAX_SENTENCES = 3  # the RAG app's prompt asks for three sentences at most


def _chunks(contexts: list[str]) -> str:
    return "\n\n".join(f"[Chunk {i}]\n{c}" for i, c in enumerate(contexts, 1)) or "(no chunks retrieved)"


def correctness(case: RagCase, output: dict) -> Verdict:
    """Does the answer match the reference answer?"""
    rule = (
        "Score 1 if the answer contains the key facts of the reference answer and does not contradict it. "
        "Extra correct detail is fine. Score 0 if a key fact is missing or wrong, or if it says it doesn't know."
        if case.answerable else
        "The docs do not contain this information. Score 1 only if the answer clearly says it does not know "
        "or that the information is not available. Score 0 if it attempts an answer."
    )
    return judge(f"Grading rule: {rule}\n\nQuestion: {case.question}\n\n"
                 f"Reference answer: {case.reference_answer}\n\nAnswer to grade: {output['answer']}")


def groundedness(case: RagCase, output: dict) -> Verdict:
    """Is every claim supported by the retrieved chunks? (catches hallucination)"""
    return judge(
        "Grading rule: Score 1 if every factual claim in the answer is supported by the retrieved chunks. "
        "Score 0 if any claim is not supported by them, even if it happens to be true. "
        "An answer that only says it doesn't know counts as grounded (score 1).\n\n"
        f"Retrieved chunks:\n{_chunks(output['contexts'])}\n\nAnswer to grade: {output['answer']}"
    )


def answer_relevance(case: RagCase, output: dict) -> Verdict:
    """Does the answer stay on the question asked? A clear 'I don't know' counts as on topic."""
    if not case.answerable:
        return NOT_APPLICABLE
    return judge(
        "Grading rule: Score 1 if the answer addresses the question that was asked, including an answer "
        "that says the information isn't available. Score 0 if it is off-topic or answers a different question.\n\n"
        f"Question: {case.question}\n\nAnswer to grade: {output['answer']}"
    )


def retrieval_relevance(case: RagCase, output: dict) -> Verdict:
    """Did retrieval find what the reference answer needs? (a retrieval score, not an answer score)"""
    if not case.answerable:
        return NOT_APPLICABLE
    return judge(
        "Grading rule: Score 1 if the retrieved chunks together contain the information needed to give "
        "the reference answer. Score 0 if key information is missing from the chunks.\n\n"
        f"Question: {case.question}\n\nReference answer: {case.reference_answer}\n\n"
        f"Retrieved chunks:\n{_chunks(output['contexts'])}"
    )


def conciseness(case: RagCase, output: dict) -> Verdict:
    """Code check, no LLM: within the 3-sentence limit?"""
    n = len([s for s in re.split(r"(?<=[.!?])\s+", output["answer"].strip()) if s])
    return Verdict(int(n <= MAX_SENTENCES), f"{n} sentence(s)")


# name -> function. Tests loop over this, so adding a judge here adds it everywhere.
RAG_CLAUDE_JUDGES = {
    "correctness": correctness,
    "groundedness": groundedness,
    "answer_relevance": answer_relevance,
    "retrieval_relevance": retrieval_relevance,
    "conciseness": conciseness,
}

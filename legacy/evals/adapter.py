"""The plug-in point for the app being evaluated.

To evaluate a different RAG app, write a function with the same shape as
`predict` below and pass it to `generate_outputs`. Nothing else changes.
"""

from typing import Callable, TypedDict


class Prediction(TypedDict):
    answer: str
    contexts: list[str]   # the retrieved chunks the answer was based on


Predictor = Callable[[str], Prediction]


def predict(question: str) -> Prediction:
    """Default adapter: the LangSmith docs RAG app in rag_app.py."""
    from rag_app import langsmith_rag  # imported here so loading the framework doesn't build the index

    result = langsmith_rag(question)
    return {"answer": result["answer"], "contexts": result["contexts"]}

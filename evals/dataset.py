"""Load the golden dataset and upload it to LangSmith."""

import csv
from dataclasses import dataclass
from pathlib import Path

from evals.config import GOLDEN_CSV, LANGSMITH_DATASET


@dataclass
class GoldenExample:
    id: str
    question: str
    reference_answer: str
    category: str      # factual | multi_fact | unanswerable
    source: str        # doc page the reference answer comes from ("" if unanswerable)


def load_golden(path: Path = GOLDEN_CSV) -> list[GoldenExample]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    examples = [GoldenExample(**{k: (row[k] or "").strip() for k in GoldenExample.__annotations__}) for row in rows]
    ids = [e.id for e in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate ids in the golden dataset")
    return examples


def push_to_langsmith(examples: list[GoldenExample], dataset_name: str = LANGSMITH_DATASET) -> str:
    """Create the LangSmith dataset if it doesn't exist yet. Returns the dataset name.

    If it already exists, nothing is uploaded: edit the CSV and use a new dataset name
    (or edit examples in the LangSmith UI) so earlier experiments stay comparable.
    """
    from langsmith import Client

    client = Client()
    if client.has_dataset(dataset_name=dataset_name):
        print(f"Dataset '{dataset_name}' already exists in LangSmith; nothing uploaded.")
        return dataset_name

    dataset = client.create_dataset(
        dataset_name,
        description="Golden questions and reference answers for the LangSmith docs RAG app.",
    )
    client.create_examples(
        dataset_id=dataset.id,
        examples=[
            {
                "inputs": {"question": e.question},
                "outputs": {"answer": e.reference_answer},
                "metadata": {"id": e.id, "category": e.category, "source": e.source},
            }
            for e in examples
        ],
    )
    print(f"Created dataset '{dataset_name}' with {len(examples)} examples.")
    return dataset_name

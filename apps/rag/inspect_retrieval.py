"""Show what the retriever returns for a question, with similarity scores.

Use it whenever an answer looks wrong: if the right text isn't in these chunks,
the problem is retrieval, not the model.

Run:  python -m apps.rag.inspect_retrieval "What is LangSmith used for?"
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("USER_AGENT", "rag-eval")

from apps.rag.retriever import get_vectorstore  # noqa: E402

question = " ".join(sys.argv[1:]) or "What is LangSmith used for?"
k = 4

store = get_vectorstore()
results = store.similarity_search_with_relevance_scores(question, k=k)

print(f"\nQuestion: {question}\n")
for rank, (doc, score) in enumerate(results, start=1):
    preview = " ".join(doc.page_content.split())[:400]
    print(f"#{rank}  score={score:.3f}  {doc.metadata.get('source', '')}")
    print(f"    {preview}\n")

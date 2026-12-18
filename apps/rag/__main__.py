"""Ask the RAG app a question:  python -m apps.rag "What is LangSmith used for?" """

import sys

from apps.rag.rag_app import langsmith_rag

question = " ".join(sys.argv[1:]) or "What is LangSmith used for?"
result = langsmith_rag(question)
print(f"\nQ: {question}\n\nA: {result['answer']}\n\nSources:")
for url in dict.fromkeys(result["sources"]):
    print(f"  - {url}")

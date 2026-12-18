"""RAG app over the LangSmith docs, built to be evaluated.

Every call returns the answer AND the retrieved contexts, because LangSmith,
DeepEval and Ragas all need the contexts to score faithfulness and retrieval.

Run it:   python rag_app.py "What is LangSmith used for?"
Import:   from rag_app import langsmith_rag, target
"""

import os
import sys

from anthropic import Anthropic
from dotenv import load_dotenv
from langsmith import traceable

load_dotenv()
os.environ.setdefault("USER_AGENT", "rag-eval")  # silences the web loader warning

from utils import get_vector_db_retriever  # noqa: E402  (needs USER_AGENT set first)

# ---- Settings you will change while experimenting --------------------------
APP_VERSION = "1.0"
MODEL_PROVIDER = "anthropic"
MODEL_NAME = "claude-haiku-5-5"   # the app model; use a different model as the judge
TOP_K = 4                          # number of chunks retrieved per question
# No temperature setting: current Claude models reject it ("temperature is deprecated").
MAX_TOKENS = 2000                  # covers the model's thinking plus a 3-sentence answer

RAG_SYSTEM_PROMPT = """You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the latest question in the conversation.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.
"""
# ---------------------------------------------------------------------------

client = Anthropic()  # reads ANTHROPIC_API_KEY
retriever = get_vector_db_retriever(k=TOP_K)


@traceable(run_type="retriever")
def retrieve_documents(question: str):
    return retriever.invoke(question)


@traceable(
    run_type="llm",
    metadata={"ls_provider": MODEL_PROVIDER, "ls_model_name": MODEL_NAME},
)
def call_claude(messages, system: str):
    return client.messages.create(
        model=MODEL_NAME,
        system=system,
        messages=messages,
        max_tokens=MAX_TOKENS,
    )


@traceable(run_type="chain")
def generate_response(question: str, documents) -> str:
    context = "\n\n".join(doc.page_content for doc in documents)
    messages = [{"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"}]
    response = call_claude(messages, system=RAG_SYSTEM_PROMPT)
    # The reply can start with a thinking block before the answer: keep only the text blocks.
    answer = "".join(block.text for block in response.content if block.type == "text").strip()
    if not answer:
        raise RuntimeError(
            f"No answer text returned (stop_reason={response.stop_reason}). "
            "If it is 'max_tokens', raise MAX_TOKENS at the top of rag_app.py."
        )
    return answer


@traceable(
    run_type="chain",
    metadata={"app_version": APP_VERSION, "model": MODEL_NAME, "top_k": TOP_K},
)
def langsmith_rag(question: str) -> dict:
    """Answer a question and return what was retrieved alongside the answer."""
    documents = retrieve_documents(question)
    answer = generate_response(question, documents)
    return {
        "answer": answer,
        "contexts": [doc.page_content for doc in documents],
        "sources": [doc.metadata.get("source", "") for doc in documents],
    }


def target(inputs: dict) -> dict:
    """Entry point for LangSmith evaluate(): takes a dataset example's inputs."""
    return langsmith_rag(inputs["question"])


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is LangSmith used for?"
    result = langsmith_rag(question)
    print(f"\nQ: {question}\n\nA: {result['answer']}\n\nSources:")
    for url in dict.fromkeys(result["sources"]):  # unique, in order
        print(f"  - {url}")
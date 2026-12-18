import os

from langchain_community.document_loaders.sitemap import SitemapLoader
from langchain_community.vectorstores import SKLearnVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Anthropic has no embeddings API, so a free local model is used instead.
# bge-small is a strong small retrieval model (about 130 MB, runs on a laptop CPU).
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# The vector store is saved here after the first run. Keep this file:
# it freezes the docs your golden dataset was written against, so scores
# stay comparable between runs even if the live LangSmith docs change.
# The name changes whenever the indexing changes, so an old index is never reused by mistake.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PERSIST_PATH = os.path.join(PROJECT_ROOT, "resources", "langsmith_docs_v2.parquet")

# Parts of a docs page that are menus or page furniture, not content.
NOISE_TAGS = ["nav", "header", "footer", "aside", "script", "style", "noscript", "svg", "button", "form"]


def page_text(soup) -> str:
    """Keep only a page's main content, so menus don't drown out the answer."""
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    main = soup.select_one("#content-area") or soup.find("article") or soup.find("main") or soup.body or soup
    title = soup.title.get_text(strip=True) if soup.title else ""
    text = main.get_text(separator="\n", strip=True)
    # The page title goes at the top of every page so each chunk is easier to match to a question.
    return f"{title}\n\n{text}" if title else text


def _embeddings() -> HuggingFaceEmbeddings:
    # Normalized vectors make cosine similarity stable and avoid NaN scores.
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True})


def _load_vectorstore() -> SKLearnVectorStore:
    embd = _embeddings()

    if os.path.exists(PERSIST_PATH):
        return SKLearnVectorStore(embedding=embd, persist_path=PERSIST_PATH, serializer="parquet")

    os.makedirs(os.path.dirname(PERSIST_PATH), exist_ok=True)
    loader = SitemapLoader(
        web_path="https://docs.langchain.com/sitemap.xml",
        filter_urls=["https://docs.langchain.com/langsmith/"],
        parsing_function=page_text,
        continue_on_failure=True,
    )
    docs = [d for d in loader.load() if len(d.page_content) > 200]  # skip empty or stub pages
    print(f"Loaded {len(docs)} LangSmith doc pages")

    # tiktoken only counts tokens for chunking; it does not call OpenAI.
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print(f"Indexed {len(chunks)} chunks")

    store = SKLearnVectorStore.from_documents(
        documents=chunks, embedding=embd, persist_path=PERSIST_PATH, serializer="parquet"
    )
    store.persist()
    return store


def get_vectorstore() -> SKLearnVectorStore:
    return _load_vectorstore()


def get_vector_db_retriever(k: int = 4):
    """Return a retriever over the LangSmith docs that fetches the top k chunks."""
    return _load_vectorstore().as_retriever(search_kwargs={"k": k})

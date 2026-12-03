"""Stage 2: resume chunks in a local Chroma vector store.

Text is split into overlapping chunks, each chunk is turned into a vector by a
small local embedding model (FastEmbed, no API key), and Chroma stores the
vectors on disk. A question is embedded the same way, and the closest chunks
come back. That's retrieval; handing those chunks to Claude is the "RAG".
"""

import os
from functools import lru_cache

import chromadb
from langchain_chroma import Chroma
from fastembed import TextEmbedding
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings

COLLECTION = "resumes"


class LocalEmbeddings(Embeddings):
    """LangChain's Embeddings interface over a FastEmbed model running on this machine."""

    def __init__(self, model_name: str, cache_dir: str):
        self.model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # BGE models embed questions slightly differently from passages.
        return next(iter(self.model.query_embed(text))).tolist()


@lru_cache
def get_embeddings() -> LocalEmbeddings:
    s = get_settings()
    # Downloads the model (~70 MB) the first time, into data/models unless
    # FASTEMBED_CACHE_PATH points somewhere shared.
    cache = os.environ.get("FASTEMBED_CACHE_PATH") or str(s.models_dir)
    return LocalEmbeddings(s.embedding_model, cache)


@lru_cache
def get_store() -> Chroma:
    s = get_settings()
    client = chromadb.PersistentClient(
        path=str(s.chroma_dir),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )
    return Chroma(client=client, collection_name=COLLECTION, embedding_function=get_embeddings())


def split_text(text: str) -> list[str]:
    s = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [c for c in splitter.split_text(text) if c.strip()]


def index_resume(resume_id: int, user_id: int, text: str) -> int:
    """Chunk, embed and store one resume. Returns the number of chunks."""
    chunks = split_text(text)
    docs = [
        Document(page_content=c, metadata={"resume_id": resume_id, "user_id": user_id, "chunk": i})
        for i, c in enumerate(chunks)
    ]
    get_store().add_documents(docs, ids=[f"resume-{resume_id}-{i}" for i in range(len(docs))])
    return len(docs)


def search_resume(resume_id: int, query: str, k: int = 4) -> list[dict]:
    """The k chunks of this resume closest in meaning to the query."""
    hits = get_store().similarity_search_with_relevance_scores(
        query, k=k, filter={"resume_id": resume_id}
    )
    return [
        {"chunk": d.metadata.get("chunk"), "relevance": round(score, 3), "text": d.page_content}
        for d, score in hits
    ]


def delete_resume(resume_id: int) -> None:
    get_store().delete(where={"resume_id": resume_id})

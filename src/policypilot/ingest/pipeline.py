"""Builds both indexes from the policy corpus.

The keyword (BM25) index is rebuilt in memory at startup from `chunks.jsonl`; the
vector index is the Chroma collection. Everything that can fail (missing key,
embedding calls, model download) happens before either index is replaced.
"""

from dataclasses import dataclass

import chromadb
from langchain_openai import OpenAIEmbeddings

from policypilot.config import Settings
from policypilot.ingest.chunking import chunk_documents, write_chunks
from policypilot.ingest.documents import load_documents


class MissingAPIKeyError(RuntimeError):
    pass


@dataclass
class IngestReport:
    documents: int
    chunks: int


def make_embeddings(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)


def preload_reranker(settings: Settings) -> None:
    from sentence_transformers import CrossEncoder

    CrossEncoder(settings.reranker_model)


def ingest(settings: Settings, *, preload_model: bool = True) -> IngestReport:
    if not settings.openai_api_key:
        raise MissingAPIKeyError("OPENAI_API_KEY is not set; add it to .env and rerun ingestion.")

    docs = load_documents(settings.policies_dir)
    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)
    vectors = make_embeddings(settings).embed_documents([c.index_text for c in chunks])
    if preload_model:
        preload_reranker(settings)

    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    if settings.chroma_collection in {c.name for c in client.list_collections()}:
        client.delete_collection(settings.chroma_collection)
    collection = client.create_collection(
        settings.chroma_collection, metadata={"hnsw:space": "cosine"}
    )
    collection.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.index_text for c in chunks],
        metadatas=[c.model_dump(exclude={"text"}) | {"text": c.text} for c in chunks],
    )
    write_chunks(chunks, settings.chunks_path)
    return IngestReport(documents=len(docs), chunks=len(chunks))

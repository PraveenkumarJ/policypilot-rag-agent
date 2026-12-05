"""Vector search over the Chroma collection built by ingestion."""

from langchain_chroma import Chroma

from policypilot.config import Settings
from policypilot.ingest.pipeline import make_embeddings


class VectorIndex:
    def __init__(self, settings: Settings):
        self._store = Chroma(
            collection_name=settings.chroma_collection,
            embedding_function=make_embeddings(settings),
            persist_directory=str(settings.chroma_dir),
            create_collection_if_not_exists=False,
        )

    def count(self) -> int:
        return self._store._collection.count()

    def search(self, query: str, k: int) -> list[str]:
        """Return up to k chunk IDs by descending similarity."""
        return [doc.id for doc in self._store.similarity_search(query, k=k)]

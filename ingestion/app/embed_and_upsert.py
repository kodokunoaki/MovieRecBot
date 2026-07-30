"""Orchestrate offline TMDB embedding and Qdrant upserts."""

from collections.abc import Iterable
from pathlib import Path

from qdrant_client.http import models

from app.build_documents import (
    MovieDocument,
    iter_documents_for_ids,
    select_top_movie_ids,
)
from app.core.config import settings
from app.embedding_client import EmbeddingClientProtocol, FastEmbedClient
from app.load_dump import load_dump
from shared.app.protocols import VectorUpsertProtocol
from shared.app.qdrant_store import QdrantStore


class IngestionPipeline:
    """Embed documents in batches and persist their matching Qdrant points."""

    def __init__(
        self,
        embedding_client: EmbeddingClientProtocol,
        vector_store: VectorUpsertProtocol,
        batch_size: int,
    ) -> None:
        self._embedding_client = embedding_client
        self._vector_store = vector_store
        self._batch_size = batch_size

    def ingest(self, documents: Iterable[MovieDocument]) -> int:
        """Ensure the collection then embed and upsert every document once."""
        self._vector_store.ensure_collection()
        ingested_count = 0
        document_batch: list[MovieDocument] = []
        for document in documents:
            document_batch.append(document)
            if len(document_batch) == self._batch_size:
                self._ingest_batch(document_batch)
                ingested_count += len(document_batch)
                document_batch = []
        if document_batch:
            self._ingest_batch(document_batch)
            ingested_count += len(document_batch)
        return ingested_count

    def _ingest_batch(self, document_batch: list[MovieDocument]) -> None:
        """Embed and persist one bounded batch of movie documents."""
        vectors = self._embedding_client.embed_batch(
            [document.text for document in document_batch]
        )
        if len(vectors) != len(document_batch):
            raise ValueError("Embedding client returned an unexpected vector count")
        points = [
            models.PointStruct(
                id=document.tmdb_id,
                vector=vector,
                payload=document.payload,
            )
            for document, vector in zip(document_batch, vectors, strict=True)
        ]
        self._vector_store.upsert_batch(points)


def run_ingestion(
    dump_path: Path,
    ingestion_limit: int,
    pipeline: IngestionPipeline,
) -> int:
    """Load, rank, embed, and persist the configured local TMDB snapshot."""
    movie_ids = set(select_top_movie_ids(load_dump(dump_path), ingestion_limit))
    documents = iter_documents_for_ids(load_dump(dump_path), movie_ids)
    return pipeline.ingest(documents)


def main() -> None:
    """Run the ingestion pipeline with the configured concrete clients."""
    pipeline = IngestionPipeline(
        embedding_client=FastEmbedClient(settings.embedding_model_name),
        vector_store=QdrantStore(settings.qdrant_url),
        batch_size=settings.ingestion_batch_size,
    )
    ingested_count = run_ingestion(
        dump_path=settings.tmdb_dump_path,
        ingestion_limit=settings.movie_ingestion_limit,
        pipeline=pipeline,
    )
    print(f"Ingested {ingested_count} movies into Qdrant.")


if __name__ == "__main__":
    main()

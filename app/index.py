"""Thin wrapper around the Chroma vector database."""
from __future__ import annotations

from typing import Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document

from app.config import Settings

COLLECTION_PREFIX = "docs-"
LEGACY_COLLECTION = "pdf_rag_documents"  # name used by the first version of this project


def open_client(settings: Settings):
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(settings.chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def collection_names(client) -> list[str]:
    return [c if isinstance(c, str) else c.name for c in client.list_collections()]


def collection_exists(client, name: str) -> bool:
    return name in collection_names(client)


def get_collection(client, name: str, create: bool = False):
    if create:
        return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
    return client.get_collection(name=name)


def delete_source(collection, filename: str) -> None:
    collection.delete(where={"source": filename})


def add_chunks(collection, chunks: Sequence[Document], vectors: Sequence[Sequence[float]]) -> None:
    collection.upsert(
        ids=[c.metadata["chunk_id"] for c in chunks],
        documents=[c.page_content for c in chunks],
        metadatas=[
            {
                "source": c.metadata["source"],
                "page": int(c.metadata["page"]),
                "document_id": c.metadata["document_id"],
                "start_index": int(c.metadata.get("start_index", 0)),
            }
            for c in chunks
        ],
        embeddings=[list(v) for v in vectors],
    )


def drop_old_collections(client, keep: str) -> list[str]:
    """Remove collections made by this app (or its first version) except the active one."""
    dropped = []
    for name in collection_names(client):
        if name != keep and (name.startswith(COLLECTION_PREFIX) or name == LEGACY_COLLECTION):
            client.delete_collection(name)
            dropped.append(name)
    return dropped

from __future__ import annotations

import logging
from contextlib import suppress

import chromadb
from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_core.documents import Document

from rag_gemma_local.config import Settings
from rag_gemma_local.embeddings.local import (
    HashEmbeddings,
    LocalSentenceTransformerEmbeddings,
)
from rag_gemma_local.index.retriever import SourceDiverseRetriever, VectorStore

_COLLECTION = "langchain"
_STAGING = "rag-gemma-local-reindex-staging"
_BACKUP = "rag-gemma-local-reindex-backup"
logger = logging.getLogger(__name__)


def get_embeddings(settings: Settings):
    provider = settings.embedding_provider.lower().strip()
    if provider == "sentence_transformers":
        return LocalSentenceTransformerEmbeddings(settings.embedding_model)
    if provider == "hash":
        return HashEmbeddings()
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {settings.embedding_provider}")


class ChromaIndex:
    def __init__(self, settings: Settings) -> None:
        self._embeddings = get_embeddings(settings)
        self._client = chromadb.PersistentClient(
            path=str(settings.chroma_db_path.resolve())
        )
        self._restore_backup()
        self.vectorstore = self._open_vectorstore()

    def _open_vectorstore(self) -> Chroma:
        return Chroma(
            client=self._client,
            collection_name=_COLLECTION,
            embedding_function=self._embeddings,
        )

    def _restore_backup(self) -> None:
        # Recover if the process stopped between the two collection renames.
        names = {collection.name for collection in self._client.list_collections()}
        if _COLLECTION not in names and _BACKUP in names:
            self._client.get_collection(_BACKUP, embedding_function=None).modify(
                name=_COLLECTION
            )

    def _delete_collection(self, name: str) -> None:
        with suppress(NotFoundError):
            self._client.delete_collection(name)

    def _cleanup_collection(self, name: str) -> None:
        try:
            self._delete_collection(name)
        except Exception:
            logger.warning("Unable to remove Chroma collection %s", name, exc_info=True)

    def replace(self, documents: list[Document]) -> None:
        """Build and swap a collection while the caller holds exclusive access."""
        self._restore_backup()
        self._delete_collection(_STAGING)
        self._delete_collection(_BACKUP)
        try:
            Chroma.from_documents(
                documents,
                embedding=self._embeddings,
                client=self._client,
                collection_name=_STAGING,
            )
            self._client.get_collection(_COLLECTION, embedding_function=None).modify(
                name=_BACKUP
            )
            self._client.get_collection(_STAGING, embedding_function=None).modify(
                name=_COLLECTION
            )
        except Exception:
            self._restore_backup()
            raise
        finally:
            self._cleanup_collection(_STAGING)

        self.vectorstore = self._open_vectorstore()
        self._cleanup_collection(_BACKUP)


def get_vectorstore(settings: Settings) -> Chroma:
    return ChromaIndex(settings).vectorstore


def get_retriever(
    settings: Settings, *, vectorstore: VectorStore | None = None
) -> SourceDiverseRetriever:
    if vectorstore is None:
        vectorstore = get_vectorstore(settings)
    return SourceDiverseRetriever(
        vectorstore=vectorstore,
        top_k=settings.rag_top_k,
        fetch_k=settings.rag_fetch_k,
        max_chunks_per_source=settings.rag_max_chunks_per_source,
    )

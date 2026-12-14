from threading import Lock

from rag_gemma_local.config import get_settings
from rag_gemma_local.rag.service import RAGAnswer, RAGService

_lock = Lock()
_service: RAGService | None = None


class IndexBusyError(RuntimeError):
    """The shared service is already answering a question or re-indexing."""


def _get_service() -> RAGService:
    """Return the shared service while the caller holds the lock."""
    global _service
    if _service is None:
        _service = RAGService(get_settings())
    return _service


def ask(question: str) -> RAGAnswer:
    with _lock:
        return _get_service().ask(question)


def reindex() -> int:
    if not _lock.acquire(blocking=False):
        raise IndexBusyError
    try:
        return _get_service().reindex()
    finally:
        _lock.release()

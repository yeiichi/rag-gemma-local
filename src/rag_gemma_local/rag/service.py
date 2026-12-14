from __future__ import annotations

from dataclasses import dataclass
from functools import cache, cached_property

from langchain_core.documents import Document

from rag_gemma_local.config import Settings, get_settings
from rag_gemma_local.index.chroma_store import ChromaIndex, get_retriever
from rag_gemma_local.llm.base import LLM
from rag_gemma_local.llm.factory import get_llm
from rag_gemma_local.rag.formatting import format_chat_history, format_docs
from rag_gemma_local.rag.prompt_builder import (
    build_contextualize_prompt,
    build_qa_prompt,
)


@dataclass(frozen=True)
class RAGAnswer:
    text: str
    documents: list[Document]


class RAGService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._index = ChromaIndex(settings)

    @cached_property
    def _llm(self) -> LLM:
        return get_llm(self._settings)

    def ask(self, question: str, history: list | None = None) -> RAGAnswer:
        llm = self._llm
        chat_history = format_chat_history(history or [])
        search_query = question
        if chat_history:
            contextualize_prompt = build_contextualize_prompt(question, chat_history)
            search_query = llm.generate(contextualize_prompt).strip()

        retriever = get_retriever(self._settings, vectorstore=self._index.vectorstore)
        docs = retriever.invoke(search_query)
        context = format_docs(docs)
        if not context:
            return RAGAnswer(
                f"No retrieved context was found in {self._settings.chroma_db_path}. "
                "Run ingestion first, or check RAW_DOCS_PATH and CHROMA_DB_PATH.",
                docs,
            )

        qa_prompt = build_qa_prompt(question, context, chat_history)
        return RAGAnswer(llm.generate(qa_prompt).strip(), docs)

    def reindex(self) -> int:
        from rag_gemma_local.ingest.chunking import split_documents
        from rag_gemma_local.ingest.loaders import load_documents

        docs = load_documents(self._settings.raw_docs_path)
        chunks = split_documents(docs)
        if chunks:
            self._index.replace(chunks)
        return len(chunks)


@cache
def _get_cli_service() -> RAGService:
    return RAGService(get_settings())


def answer_question(question: str, history: list | None = None) -> str:
    return _get_cli_service().ask(question, history).text

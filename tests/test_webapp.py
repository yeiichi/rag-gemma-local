from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from rag_gemma_local.rag.service import RAGAnswer
from webapp.chat import rag_singleton


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    django = pytest.importorskip("django")
    from django.test import Client, override_settings

    monkeypatch.setenv("DJANGO_SETTINGS_MODULE", "webapp.config.settings")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    django.setup()
    with override_settings(ALLOWED_HOSTS=["testserver"]):
        yield Client(enforce_csrf_checks=True)


def _csrf_token(client) -> str:
    page = client.get("/")
    assert page.status_code == 200
    assert b"Ask your documents" in page.content
    assert b"Re-index documents" in page.content
    return client.cookies["csrftoken"].value


def test_question_shows_answer_and_sources(client, monkeypatch) -> None:
    ask = Mock(
        return_value=RAGAnswer(
            "Use llama.cpp.",
            [
                Document(
                    page_content="Recommended runtime: <llama.cpp>",
                    metadata={"source": "guides/runtime.pdf", "page": 1},
                )
            ],
        )
    )
    monkeypatch.setattr(rag_singleton, "ask", ask)

    response = client.post(
        "/",
        {"question": " Which runtime? ", "csrfmiddlewaretoken": _csrf_token(client)},
    )

    assert response.status_code == 200
    assert b"Use llama.cpp." in response.content
    assert b"runtime.pdf - Page 2" in response.content
    assert b"Recommended runtime: &lt;llama.cpp&gt;" in response.content
    ask.assert_called_once_with("Which runtime?")


def test_empty_question_does_not_call_rag(client, monkeypatch) -> None:
    ask = Mock()
    monkeypatch.setattr(rag_singleton, "ask", ask)

    response = client.post(
        "/", {"question": "  ", "csrfmiddlewaretoken": _csrf_token(client)}
    )

    assert response.status_code == 400
    assert b"Enter a question." in response.content
    ask.assert_not_called()


def test_reindex_requires_post_and_csrf_then_redirects(client, monkeypatch) -> None:
    reindex = Mock(return_value=3)
    monkeypatch.setattr(rag_singleton, "reindex", reindex)

    assert client.get("/reindex/").status_code == 405
    assert client.post("/reindex/").status_code == 403
    reindex.assert_not_called()

    response = client.post(
        "/reindex/", {"csrfmiddlewaretoken": _csrf_token(client)}, follow=True
    )

    assert response.redirect_chain == [("/", 302)]
    assert b"Indexed 3 document passages." in response.content
    reindex.assert_called_once_with()


def test_reindex_reports_busy_index(client, monkeypatch) -> None:
    monkeypatch.setattr(
        rag_singleton, "reindex", Mock(side_effect=rag_singleton.IndexBusyError)
    )

    response = client.post("/reindex/", {"csrfmiddlewaretoken": _csrf_token(client)})

    assert response.status_code == 409
    assert b"The document index is busy." in response.content


def test_workers_share_service_and_exclude_reindex_during_query(monkeypatch) -> None:
    query_started = Event()
    release_query = Event()
    answer = RAGAnswer("Answer", [])

    def ask(question: str) -> RAGAnswer:
        if question == "First":
            query_started.set()
            assert release_query.wait(timeout=5)
        return answer

    service = Mock(ask=Mock(side_effect=ask), reindex=Mock(return_value=1))
    factory = Mock(return_value=service)
    monkeypatch.setattr(rag_singleton, "RAGService", factory)
    monkeypatch.setattr(rag_singleton, "_service", None)

    with ThreadPoolExecutor(max_workers=4) as workers:
        first = workers.submit(rag_singleton.ask, "First")
        try:
            assert query_started.wait(timeout=5)
            second = workers.submit(rag_singleton.ask, "Second")
            with pytest.raises(rag_singleton.IndexBusyError):
                rag_singleton.reindex()
            assert service.ask.call_count == 1
        finally:
            release_query.set()
        assert first.result(timeout=5) is answer
        assert second.result(timeout=5) is answer

    assert rag_singleton.reindex() == 1
    factory.assert_called_once()
    service.reindex.assert_called_once_with()

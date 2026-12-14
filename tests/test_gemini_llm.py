import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from rag_gemma_local.config import get_settings
from rag_gemma_local.llm.factory import get_llm
from rag_gemma_local.llm.gemini import GeminiLLM


@pytest.fixture
def genai_client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock()
    genai = SimpleNamespace(Client=client)
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=genai))
    return client


def test_gemini_provider_generates_text(
    monkeypatch: pytest.MonkeyPatch, genai_client: Mock
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", " Gemini ")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom")
    generate_content = genai_client.return_value.models.generate_content
    generate_content.return_value = SimpleNamespace(text="Generated answer")

    llm = get_llm(get_settings())

    assert isinstance(llm, GeminiLLM)
    assert llm.generate("Test prompt") == "Generated answer"
    genai_client.assert_called_once_with(api_key="test-key")
    generate_content.assert_called_once_with(
        model="gemini-custom", contents="Test prompt"
    )


def test_gemini_model_defaults_to_flash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    assert get_settings().gemini_model == "gemini-2.5-flash"


def test_gemini_requires_api_key(
    monkeypatch: pytest.MonkeyPatch, genai_client: Mock
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiLLM(get_settings())

    genai_client.assert_not_called()


def test_gemini_reports_missing_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "google", ModuleType("google"))
    monkeypatch.delitem(sys.modules, "google.genai", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    with pytest.raises(ImportError, match="uv sync --extra gemini"):
        GeminiLLM(get_settings())


def test_gemini_reports_missing_text(
    monkeypatch: pytest.MonkeyPatch, genai_client: Mock
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    generate_content = genai_client.return_value.models.generate_content
    generate_content.return_value = SimpleNamespace(text=None)
    llm = GeminiLLM(get_settings())

    with pytest.raises(RuntimeError, match="no generated text"):
        llm.generate("Test prompt")

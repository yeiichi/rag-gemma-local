from __future__ import annotations

from rag_gemma_local.config import Settings
from rag_gemma_local.llm.base import LLM


class GeminiLLM(LLM):
    def __init__(self, settings: Settings) -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "Gemini requires google-genai. "
                "Install it with `uv sync --extra gemini`."
            ) from exc

        api_key = (settings.gemini_api_key or "").strip()
        if not api_key:
            raise ValueError("Set GEMINI_API_KEY to use LLM_PROVIDER=gemini.")

        self._client = genai.Client(api_key=api_key)
        self._model = settings.gemini_model

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
        )
        text = response.text
        if not text:
            raise RuntimeError("Gemini returned no generated text.")
        return text

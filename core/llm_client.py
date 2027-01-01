"""Unified lightweight LLM client supporting Groq and Gemini with graceful offline fallback."""
from __future__ import annotations

import logging
from typing import Optional

import config

logger = logging.getLogger(__name__)


class LLMClient:
    """Thin provider-agnostic text & JSON generator for Groq and Gemini APIs."""

    def __init__(self, provider: Optional[str] = None):
        self.provider = (provider or config.get_active_llm_provider()).lower()
        self._client = None
        self.model = ""
        self.available = False

        if self.provider == "groq" and config.has_groq_key():
            try:
                from groq import Groq  # type: ignore

                self._client = Groq(api_key=config.GROQ_API_KEY)
                self.model = config.GROQ_MODEL
                self.available = True
            except Exception as exc:
                logger.warning("Failed to initialize Groq client: %s", exc)
                self.provider = "none"
        elif self.provider == "gemini" and config.has_gemini_key():
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=config.GEMINI_API_KEY)
                self.model = config.GEMINI_MODEL
                self.available = True
            except Exception as exc:
                logger.warning("Failed to initialize Gemini client: %s", exc)
                self.provider = "none"
        else:
            self.provider = "none"

    @property
    def label(self) -> str:
        if not self.available:
            return "offline_deterministic"
        return f"{self.provider}:{self.model}"

    def generate_text(self, prompt: str, temperature: float = 0.4, max_tokens: int = 256) -> Optional[str]:
        """Return generated text or None on failure / offline mode."""
        if not self.available or self._client is None:
            return None
        try:
            if self.provider == "groq":
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return (resp.choices[0].message.content or "").strip()
            if self.provider == "gemini":
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )
                return (resp.text or "").strip()
        except Exception as exc:
            logger.warning("LLM text generation failed (%s): %s", self.provider, exc)
        return None

    def generate_json(self, prompt: str, temperature: float = 0.3, max_tokens: int = 2048) -> Optional[str]:
        """Return raw JSON string from Groq or Gemini, or None on failure / offline mode."""
        if not self.available or self._client is None:
            return None
        try:
            if self.provider == "groq":
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You return only valid JSON matching the requested schema.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return (resp.choices[0].message.content or "").strip()
            if self.provider == "gemini":
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                return (resp.text or "").strip()
        except Exception as exc:
            logger.warning("LLM JSON generation failed (%s): %s", self.provider, exc)
        return None

"""
Gemini LLM client wrapper
"""
from typing import List, Optional, Dict, Any

import os
from config import GEMINI_API_KEY, GEMINI_MODEL, GEMINI_ENABLED

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except Exception:
    GENAI_AVAILABLE = False


class GeminiClient:
    """Lightweight wrapper around Google Generative AI (Gemini)."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None) -> None:
        self.api_key: str = api_key or GEMINI_API_KEY or ""
        self.model_name: str = model_name or GEMINI_MODEL
        self.is_enabled: bool = GEMINI_ENABLED and GENAI_AVAILABLE and bool(self.api_key)

        if self.is_enabled:
            genai.configure(api_key=self.api_key)
            self._model = genai.GenerativeModel(self.model_name)
        else:
            self._model = None

    def is_available(self) -> bool:
        return self.is_enabled and self._model is not None

    def generate_text(self, prompt: str, system: Optional[str] = None, max_output_tokens: int = 512) -> Dict[str, Any]:
        if not self.is_available():
            return {"error": "Gemini not available or API key missing"}
        try:
            contents: List[Dict[str, Any]] = []
            if system:
                contents.append({"role": "user", "parts": [system]})
            contents.append({"role": "user", "parts": [prompt]})

            response = self._model.generate_content(contents, generation_config={
                "max_output_tokens": max_output_tokens
            })

            text = getattr(response, "text", None)
            if text is None and hasattr(response, "candidates") and response.candidates:
                # Fallback if SDK version differs
                text = response.candidates[0].content.parts[0].text

            return {"text": text or ""}
        except Exception as e:
            return {"error": str(e)}



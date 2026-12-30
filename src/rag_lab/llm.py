"""Ollama text-generation client."""

import requests

from rag_lab.config import OLLAMA_BASE_URL, OLLAMA_MODEL


class OllamaClient:
    def __init__(self, base_url: str = OLLAMA_BASE_URL, model: str = OLLAMA_MODEL):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, prompt: str, timeout: int = 180) -> str:
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                "Could not reach Ollama. Start Ollama and pull the configured model "
                f"({self.model}) before asking questions."
            ) from exc

        payload = response.json()
        answer = payload.get("response", "").strip()
        if not answer:
            raise RuntimeError("The LLM returned an empty response.")
        return answer

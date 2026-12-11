"""LLM providers: offline default, optional OpenAI, optional local (OpenAI-compatible, e.g. Ollama).
External transmission requires explicit authorisation and masks identifiers first."""
from __future__ import annotations

import json, urllib.request

from ..security.security import mask_text


class OfflineLLM:
    name = "offline"

    def complete(self, prompt: str, names=None) -> str:
        return "Summary of deterministic findings:\n" + prompt.split("\n", 1)[-1]


class OpenAILLM:
    name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", authorised: bool = False,
                 base_url: str = "https://api.openai.com/v1", local: bool = False):
        self.key, self.model, self.authorised, self.base, self.local = api_key, model, authorised, base_url.rstrip("/"), local

    def complete(self, prompt: str, names=None) -> str:
        if not self.local and not self.authorised:
            raise PermissionError("Sending data to an external AI API requires explicit user authorisation (Settings).")
        body = json.dumps({"model": self.model, "messages": [
            {"role": "system", "content": "You are a credit analyst assistant. Output is a preliminary view, not a sanction decision."},
            {"role": "user", "content": mask_text(prompt, names)}]}).encode()
        req = urllib.request.Request(f"{self.base}/chat/completions", body,
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]


def local_llm(model="llama3", base_url="http://localhost:11434/v1"):
    return OpenAILLM("local", model, True, base_url, local=True)

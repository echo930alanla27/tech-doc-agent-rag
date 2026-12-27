from __future__ import annotations

import time
from dataclasses import dataclass

from openai import OpenAI

from doc_agent.config import settings


@dataclass
class LLMResponse:
    content: str
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class LLMClient:
    """OpenAI-compatible client supporting DeepSeek, Qwen, and future vLLM deployments."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or settings.llm_api_key
        self.base_url = base_url or settings.llm_base_url
        self.model = model or settings.llm_model
        if not self.api_key:
            raise ValueError(
                "LLM_API_KEY is empty. Copy .env.example to .env and configure your API key."
            )
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_s = time.perf_counter() - t0
        choice = resp.choices[0].message.content or ""
        usage = resp.usage
        return LLMResponse(
            content=choice.strip(),
            latency_s=latency_s,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model=self.model,
        )

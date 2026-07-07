from __future__ import annotations

import os
from typing import Optional
import httpx

from autodata.core.errors import LLMError
from autodata.llm.base import LLMClient, LLMMessage, LLMResponse, normalize_messages


class OpenAICompatibleClient(LLMClient):
    """Minimal async client for OpenAI-compatible /v1/chat/completions endpoints."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 90.0,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY")
        self.base_url = (base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.timeout = timeout
        if not self.api_key:
            raise LLMError("Missing OPENAI_COMPATIBLE_API_KEY")

    async def complete(
        self,
        messages: list[LLMMessage | dict[str, str]],
        model: str,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        response_format: Optional[str] = None,
    ) -> LLMResponse:
        payload: dict = {
            "model": model,
            "messages": normalize_messages(messages),
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_format == "json":
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                res = await client.post(url, headers=headers, json=payload)
                res.raise_for_status()
                data = res.json()
        except Exception as e:
            raise LLMError(f"LLM request failed: {e}") from e

        try:
            content = data["choices"][0]["message"]["content"]
        except Exception as e:
            raise LLMError(f"Malformed LLM response: {data}") from e

        usage = data.get("usage") or {}
        return LLMResponse(content=content, model=model, raw=data, token_usage=usage)

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional
from pydantic import BaseModel, Field


class LLMMessage(BaseModel):
    role: str
    content: str


class LLMResponse(BaseModel):
    content: str
    model: str
    raw: dict[str, Any] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(default_factory=dict)


class LLMClient(ABC):
    @abstractmethod
    async def complete(
        self,
        messages: list[LLMMessage | dict[str, str]],
        model: str,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        response_format: Optional[str] = None,
    ) -> LLMResponse:
        raise NotImplementedError


def normalize_messages(messages: list[LLMMessage | dict[str, str]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for m in messages:
        if isinstance(m, LLMMessage):
            normalized.append({"role": m.role, "content": m.content})
        else:
            normalized.append({"role": m["role"], "content": m["content"]})
    return normalized

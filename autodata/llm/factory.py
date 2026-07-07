from __future__ import annotations

from autodata.core.schemas import AppConfig
from autodata.llm.base import LLMClient
from autodata.llm.mock import MockLLMClient
from autodata.llm.openai_compatible import OpenAICompatibleClient


def build_llm_client(config: AppConfig) -> LLMClient:
    if config.llm_provider == "mock":
        return MockLLMClient()
    if config.llm_provider == "openai_compatible":
        return OpenAICompatibleClient()
    raise ValueError(f"Unsupported llm_provider: {config.llm_provider}")

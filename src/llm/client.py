import time
from typing import Any

from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel

from src.config import Settings
from src.config import settings as default_settings

TRANSIENT_EXCEPTIONS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)


class LLMResponse(BaseModel):
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


class LLMClient:
    def __init__(
        self,
        config: Settings | None = None,
        *,
        max_retries: int = 2,
        retry_base_delay: float = 1.0,
    ) -> None:
        self.config = config or default_settings
        self.model_name = self.config.model_name
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._client = OpenAI(
            api_key=self.config.openai_api_key,
            base_url=self.config.openai_base_url,
            max_retries=0,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> LLMResponse:
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                response = self._client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                )
            except TRANSIENT_EXCEPTIONS as exc:
                if attempt >= self.max_retries:
                    logger.error(
                        "LLM chat failed after {} retries | model={} error={}",
                        self.max_retries,
                        self.model_name,
                        exc,
                    )
                    raise
                delay = self.retry_base_delay * (2**attempt)
                logger.warning(
                    "Transient LLM error ({}), retrying {}/{} in {:.1f}s | model={}",
                    type(exc).__name__,
                    attempt + 1,
                    self.max_retries,
                    delay,
                    self.model_name,
                )
                time.sleep(delay)
                continue

            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            content = ""
            if response.choices and response.choices[0].message.content:
                content = response.choices[0].message.content

            usage = response.usage
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            total_tokens = int(getattr(usage, "total_tokens", 0) or 0)

            logger.info(
                "LLM chat completed | model={} latency_ms={:.2f} "
                "prompt_tokens={} completion_tokens={} total_tokens={}",
                self.model_name,
                latency_ms,
                prompt_tokens,
                completion_tokens,
                total_tokens,
            )

            return LLMResponse(
                content=content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
            )

        raise RuntimeError("Unreachable retry loop termination")

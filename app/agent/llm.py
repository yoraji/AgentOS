import json
from collections.abc import Callable
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings

TModel = TypeVar("TModel", bound=BaseModel)


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def available(self) -> bool:
        return bool(self.settings.openai_api_key)

    async def complete_json(
        self,
        schema: type[TModel],
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.8,
        max_tokens: int = 2400,
        preprocess: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> TModel:
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")

        def validate(raw_text: str) -> TModel:
            data = json.loads(raw_text)
            if preprocess is not None and isinstance(data, dict):
                data = preprocess(data)
            return schema.model_validate(data)

        payload = {
            "model": self.settings.openai_model,
            "response_format": {"type": "json_object"},
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(
                f"{self.settings.openai_base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            raw = response.json()["choices"][0]["message"]["content"]

        try:
            return validate(raw)
        except (json.JSONDecodeError, ValidationError) as first_error:
            repair_prompt = (
                f"{user_prompt}\n\nYour previous output failed schema validation:\n{first_error}\n"
                f"Previous output:\n{raw[:2000]}\nReturn corrected valid JSON only."
            )
            payload["messages"][1]["content"] = repair_prompt
            async with httpx.AsyncClient(timeout=90.0) as client:
                retry = await client.post(
                    f"{self.settings.openai_base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                retry.raise_for_status()
                repaired = retry.json()["choices"][0]["message"]["content"]
            return validate(repaired)

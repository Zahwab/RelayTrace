"""Model adapter boundary. Model-facing calls receive images and questions only."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Mapping
from typing import Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ModelAdapter(Protocol):
    name: str
    is_mock: bool

    def predict(self, images: Sequence[bytes], question: str) -> dict[str, object]:
        """Return a model response without receiving private task metadata."""
        ...


class MockAdapter:
    name = "mock"
    is_mock = True

    def predict(self, images: Sequence[bytes], question: str) -> dict[str, object]:
        if not images or not question.strip():
            raise ValueError("Mock adapter requires at least one image and a question")
        return {"answer": "mock response", "status": "not a benchmark result"}


class OpenAICompatibleVisionAdapter:
    """Minimal configurable adapter for an OpenAI-compatible vision endpoint."""

    name = "configured-vision-api"
    is_mock = False

    def __init__(self, endpoint: str, api_key: str, model: str, timeout: int = 60):
        if not endpoint or not api_key or not model:
            raise ValueError("Endpoint, API key, and model must all be configured")
        self._endpoint = endpoint
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    @classmethod
    def from_env(
        cls, secrets: Mapping[str, str] | None = None
    ) -> "OpenAICompatibleVisionAdapter":
        names = ("RELAYTRACE_API_URL", "RELAYTRACE_API_KEY", "RELAYTRACE_MODEL")
        values = {
            name: os.environ.get(name) or (secrets or {}).get(name)
            for name in names
        }
        missing = [
            name
            for name in names
            if not values[name]
        ]
        if missing:
            raise ValueError(f"Missing required configuration values: {', '.join(missing)}")
        return cls(
            values["RELAYTRACE_API_URL"],
            values["RELAYTRACE_API_KEY"],
            values["RELAYTRACE_MODEL"],
        )

    def predict(self, images: Sequence[bytes], question: str) -> dict[str, object]:
        if not images or not question.strip():
            raise ValueError("Vision adapter requires at least one image and a question")
        content: list[dict[str, object]] = [{"type": "text", "text": question}]
        for image in images:
            encoded = base64.b64encode(image).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                }
            )
        payload = json.dumps(
            {
                "model": self._model,
                "messages": [{"role": "user", "content": content}],
            }
        ).encode("utf-8")
        request = Request(
            self._endpoint,
            data=payload,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self._timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise RuntimeError(f"Vision API returned HTTP {error.code}") from None
        except URLError:
            raise RuntimeError("Vision API request failed; check endpoint connectivity") from None
        try:
            text = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("Vision API response did not contain a message") from error
        if isinstance(text, list):
            text = " ".join(
                str(part.get("text", "")) for part in text if isinstance(part, dict)
            )
        return {"answer": str(text), "status": "real model response"}

"""Model adapter boundary. Model-facing calls receive images and questions only."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from relaytrace.scoring import coerce_prediction


class ModelAdapter(Protocol):
    name: str
    is_mock: bool

    def predict(self, images: Sequence[bytes], question: str) -> dict[str, object]:
        """Return a model response without receiving private task metadata."""
        ...


def _read_dotenv(dotenv_path: Path = Path(".env")) -> dict[str, str]:
    """Read key=value pairs from a local .env file without mutating os.environ."""
    if not dotenv_path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, raw_val = stripped.split("=", 1)
        key = key.strip()
        val = raw_val.strip().strip('"').strip("'")
        if key and val:
            values[key] = val
    return values


class MockAdapter:
    """Development-only local smoke-test adapter. Never produces real benchmark evidence."""

    name = "mock"
    is_mock = True

    def predict(self, images: Sequence[bytes], question: str) -> dict[str, object]:
        if not images or not question.strip():
            raise ValueError("Mock adapter requires at least one image and a question")
        return {"answer": "mock response", "status": "not a benchmark result"}


class OpenAICompatibleVisionAdapter:
    """Configurable adapter for an official OpenAI-compatible vision endpoint."""

    name = "configured-vision-api"
    is_mock = False

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        model: str,
        timeout: int = 60,
        *,
        structured_prompt: bool = True,
    ):
        if not endpoint or not api_key or not model:
            raise ValueError("Endpoint, API key, and model must all be configured")
        self._endpoint = endpoint
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._structured_prompt = structured_prompt

    @classmethod
    def from_env(
        cls,
        secrets: Mapping[str, str] | None = None,
        dotenv_path: Path | None = Path(".env"),
    ) -> "OpenAICompatibleVisionAdapter":
        names = ("RELAYTRACE_API_URL", "RELAYTRACE_API_KEY", "RELAYTRACE_MODEL")
        dotenv_values = _read_dotenv(dotenv_path) if dotenv_path is not None else {}
        values = {
            name: os.environ.get(name) or (secrets or {}).get(name) or dotenv_values.get(name)
            for name in names
        }
        missing = [name for name in names if not values[name]]
        if missing:
            raise ValueError(f"Missing required configuration values: {', '.join(missing)}")
        return cls(
            values["RELAYTRACE_API_URL"],  # type: ignore[arg-type]
            values["RELAYTRACE_API_KEY"],  # type: ignore[arg-type]
            values["RELAYTRACE_MODEL"],  # type: ignore[arg-type]
        )

    def _build_prompt(self, question: str) -> str:
        if not self._structured_prompt:
            return question
        return (
            f"{question}\n\n"
            "Inspect the schematic image(s) carefully, paying attention to switch positions, "
            "NO (open gap | |) vs NC (slashed |/| ) relay contacts, fuses, and crossing arcs vs junction dots.\n"
            "Reply with a JSON object containing:\n"
            '- "answer": concise answer ("yes", "no", "A", "B", or component ID like "F1")\n'
            '- "active_path_components": list of energized two-terminal component IDs in the primary schematic\n'
            '- "reasoning": brief step-by-step trace'
        )

    def predict(self, images: Sequence[bytes], question: str) -> dict[str, object]:
        if not images or not question.strip():
            raise ValueError("Vision adapter requires at least one image and a question")
        content: list[dict[str, object]] = [{"type": "text", "text": self._build_prompt(question)}]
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
                "temperature": 0,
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
        raw_str = str(text)
        coerced = coerce_prediction(raw_str)
        if isinstance(coerced, dict):
            output: dict[str, object] = {
                "answer": str(coerced.get("answer", coerced.get("component_id", raw_str))),
                "status": "real model response",
                "raw_text": raw_str,
            }
            if isinstance(coerced.get("active_path_components"), list):
                output["active_path_components"] = coerced["active_path_components"]
            if "reasoning" in coerced:
                output["reasoning"] = coerced["reasoning"]
            return output
        return {"answer": raw_str, "status": "real model response"}

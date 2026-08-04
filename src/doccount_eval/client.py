# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

"""Generic OpenAI-compatible multimodal chat client helpers."""

from __future__ import annotations

import email.utils
import json
from dataclasses import dataclass
from typing import Any

import httpx

RETRYABLE_STATUS_CODES = {408, 409, 425, 429}
RESERVED_PAYLOAD_KEYS = {"model", "messages", "temperature", "top_p", "max_tokens"}


@dataclass
class RequestFailure(Exception):
    message: str
    retryable: bool
    retry_after_seconds: float | None = None

    def __str__(self) -> str:
        return self.message


def chat_completions_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized
    return normalized + "/chat/completions"


def parse_json_object(value: str | None, *, argument_name: str) -> dict[str, Any]:
    if not value:
        return {}
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise TypeError(f"{argument_name} must decode to a JSON object")
    return parsed


def build_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    top_p: float | None,
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    extra_body = extra_body or {}
    reserved = RESERVED_PAYLOAD_KEYS.intersection(extra_body)
    if reserved:
        raise ValueError(
            f"extra request body cannot override reserved keys: {sorted(reserved)}"
        )
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    payload.update(extra_body)
    return payload


async def post_chat_completion(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    try:
        response = await client.post(url, json=payload)
    except (httpx.TimeoutException, httpx.NetworkError) as exc:
        raise RequestFailure(f"{type(exc).__name__}: {exc}", retryable=True) from exc
    except httpx.HTTPError as exc:
        raise RequestFailure(f"{type(exc).__name__}: {exc}", retryable=True) from exc

    retryable = (
        response.status_code in RETRYABLE_STATUS_CODES or response.status_code >= 500
    )
    if response.status_code >= 400:
        body = response.text.replace("\n", " ")[:1200]
        raise RequestFailure(
            f"HTTP {response.status_code}: {body}",
            retryable=retryable,
            retry_after_seconds=_retry_after_seconds(response),
        )
    try:
        data = response.json()
    except (json.JSONDecodeError, ValueError) as exc:
        raise RequestFailure(
            "HTTP 2xx response was not valid JSON", retryable=True
        ) from exc
    if not isinstance(data, dict):
        raise RequestFailure("HTTP 2xx response JSON was not an object", retryable=True)
    return data


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = email.utils.parsedate_to_datetime(value)
            now = email.utils.parsedate_to_datetime(response.headers.get("Date", ""))
            return max(0.0, (retry_at - now).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None

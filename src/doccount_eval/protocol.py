# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

"""Prompt, multimodal request, and answer parsing utilities."""

from __future__ import annotations

import base64
import json
import re
from typing import Any

ANSWER_TAG_RE = re.compile(r"<answer>\s*(-?\d+)\s*</answer>", re.IGNORECASE)
FINAL_ANSWER_RE = re.compile(r"<answer>\s*(-?\d+)\s*</answer>\s*$", re.IGNORECASE)
INTEGER_RE = re.compile(r"(?<![\w.-])-?\d+(?!\.\d)(?!\w)")


def parse_answer(
    text: str, *, allow_integer_fallback: bool = False
) -> tuple[int | None, str]:
    """Parse the protocol's single final answer tag.

    The primary benchmark protocol requires exactly one ``<answer>N</answer>``
    tag and requires it to be the final non-whitespace content. A permissive
    last-integer fallback is available only for diagnostic comparisons.
    """

    text = text or ""
    matches = ANSWER_TAG_RE.findall(text)
    final_match = FINAL_ANSWER_RE.search(text)
    if len(matches) == 1 and final_match:
        return int(final_match.group(1)), "answer_tag"
    if len(matches) > 1:
        return None, "multiple_answer_tags"
    if len(matches) == 1:
        return None, "answer_tag_not_final"
    if not allow_integer_fallback:
        return None, "missing_answer_tag"
    integers = INTEGER_RE.findall(text)
    if not integers:
        return None, "no_integer"
    return int(integers[-1]), "last_integer_fallback"


def image_data_url(image_bytes: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def build_messages(
    prompt: str, image_url: str, *, image_position: str = "before"
) -> list[dict[str, Any]]:
    if image_position not in {"before", "after"}:
        raise ValueError("image_position must be 'before' or 'after'")
    image = {"type": "image_url", "image_url": {"url": image_url}}
    text = {"type": "text", "text": prompt}
    content = [image, text] if image_position == "before" else [text, image]
    return [{"role": "user", "content": content}]


def extract_response_text(response: dict[str, Any]) -> str:
    message = _message(response)
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif item.get("type") == "text" and isinstance(item.get("content"), str):
                parts.append(item["content"])
        return "\n".join(parts)
    return ""


def extract_reasoning_text(response: dict[str, Any]) -> str:
    message = _message(response)
    provider_fields = message.get("provider_specific_fields")
    if not isinstance(provider_fields, dict):
        provider_fields = {}
    for container in (message, provider_fields):
        for key in ("reasoning", "reasoning_content"):
            value = container.get(key)
            if isinstance(value, str):
                return value
    details = message.get("reasoning_details")
    if details:
        return json.dumps(details, ensure_ascii=False)
    return ""


def response_finish_reason(response: dict[str, Any]) -> str | None:
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        value = choices[0].get("finish_reason")
        return value if isinstance(value, str) else None
    return None


def _message(response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("response does not contain choices[0]")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise TypeError("response does not contain choices[0].message")
    return message

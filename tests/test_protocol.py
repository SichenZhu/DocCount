# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from doccount_eval.client import build_payload, chat_completions_url
from doccount_eval.protocol import build_messages, extract_response_text, parse_answer


@pytest.mark.parametrize(
    ("text", "answer", "status"),
    [
        ("Rationale.\n<answer>8</answer>", 8, "answer_tag"),
        ("<answer>8</answer>\nextra", None, "answer_tag_not_final"),
        ("<answer>7</answer>\n<answer>8</answer>", None, "multiple_answer_tags"),
        ("The count is 8.", None, "missing_answer_tag"),
    ],
)
def test_strict_answer_protocol(text, answer, status):
    assert parse_answer(text) == (answer, status)


def test_integer_fallback_is_explicit():
    assert parse_answer("The count is 8.", allow_integer_fallback=True) == (
        8,
        "last_integer_fallback",
    )
    assert parse_answer("The ratio is 3.14.", allow_integer_fallback=True) == (
        None,
        "no_integer",
    )


def test_multimodal_payload_preserves_prompt_and_order():
    messages = build_messages("prompt text", "data:image/jpeg;base64,AA==")
    payload = build_payload(
        model="org/model",
        messages=messages,
        temperature=1.0,
        top_p=0.95,
        max_tokens=32768,
        extra_body={"reasoning_effort": "high"},
    )
    content = payload["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image_url", "text"]
    assert content[1]["text"] == "prompt text"
    assert payload["reasoning_effort"] == "high"


def test_reserved_payload_fields_cannot_be_overridden():
    for key, value in (("messages", []), ("max_tokens", 1), ("temperature", 0)):
        with pytest.raises(ValueError):
            build_payload(
                model="org/model",
                messages=[],
                temperature=1.0,
                top_p=None,
                max_tokens=10,
                extra_body={key: value},
            )


def test_endpoint_normalization_and_content_list():
    assert chat_completions_url("https://api.example.com/v1") == (
        "https://api.example.com/v1/chat/completions"
    )
    assert chat_completions_url("https://api.example.com/v1/chat/completions") == (
        "https://api.example.com/v1/chat/completions"
    )
    response = {"choices": [{"message": {"content": [{"type": "text", "text": "ok"}]}}]}
    assert extract_response_text(response) == "ok"

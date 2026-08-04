# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio

import httpx
from doccount_eval.dataset import BenchmarkSample
from doccount_eval.evaluate import evaluate_sample


def args():
    return argparse.Namespace(
        run_name="test-run",
        model="org/model",
        backend="api",
        shard_id=0,
        num_shards=1,
        temperature=1.0,
        top_p=0.95,
        max_tokens=32768,
        image_position="before",
        max_retries=2,
        allow_integer_fallback=False,
        retry_parse_failures=False,
        retry_backoff=0.0,
        retry_backoff_max=0.0,
        retry_jitter=0.0,
    )


def sample():
    return BenchmarkSample(
        dataset_index=0,
        sample_id="sample-0",
        image_bytes=b"\xff\xd8\xffmock-jpeg",
        image_name="sample-0.jpg",
        image_mime_type="image/jpeg",
        image_width=100,
        image_height=200,
        image_sha256="unused-in-this-unit-test",
        target_class="Table",
        target_class_slug="table",
        class_definition="A table definition.",
        question="Count the tables.",
        prompt="Count carefully.\n<answer>N</answer>",
        answer=2,
    )


def test_retryable_status_is_retried_and_raw_response_is_saved():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, text="busy", request=request)
        return httpx.Response(
            200,
            json={
                "id": "response-1",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "Two regions match.\n<answer>2</answer>",
                            "reasoning_content": "I inspected both regions.",
                        },
                    }
                ],
                "usage": {"total_tokens": 123},
            },
            request=request,
        )

    async def run_test():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await evaluate_sample(
                client=client,
                endpoint="https://api.example.com/v1/chat/completions",
                args=args(),
                sample=sample(),
                extra_body={},
            )

    result = asyncio.run(run_test())
    assert calls == 2
    assert result["status"] == "ok"
    assert result["attempts"] == 2
    assert result["parsed_answer"] == 2
    assert result["correct"] is True
    assert result["response_text"].endswith("<answer>2</answer>")
    assert result["reasoning_text"] == "I inspected both regions."
    assert result["attempt_errors"] == ["HTTP 429: busy"]


def test_nonretryable_client_error_is_recorded_once():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(400, text="invalid request", request=request)

    async def run_test():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await evaluate_sample(
                client=client,
                endpoint="https://api.example.com/v1/chat/completions",
                args=args(),
                sample=sample(),
                extra_body={},
            )

    result = asyncio.run(run_test())
    assert calls == 1
    assert result["status"] == "request_error"
    assert result["attempts"] == 1
    assert result["parse_status"] == "request_error"
    assert result["error"] == "HTTP 400: invalid request"

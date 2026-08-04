# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

"""Concurrent, resumable DocCount evaluation over a chat-completions endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .client import (
    RequestFailure,
    build_payload,
    chat_completions_url,
    parse_json_object,
    post_chat_completion,
)
from .dataset import (
    BenchmarkSample,
    load_benchmark_dataset,
    load_sample,
    selected_indices,
)
from .protocol import (
    build_messages,
    extract_reasoning_text,
    extract_response_text,
    image_data_url,
    parse_answer,
    response_finish_reason,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_env_file(path: str | None) -> None:
    if not path:
        return
    env_path = Path(path).expanduser()
    if not env_path.exists():
        raise FileNotFoundError(env_path)
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key:
            os.environ.setdefault(key, value)


def resolve_base_url(args: argparse.Namespace) -> str:
    value = args.base_url or os.environ.get("MODEL_API_BASE_URL")
    if value:
        return value
    if args.backend == "vllm":
        return "http://127.0.0.1:8000/v1"
    raise ValueError("set --base-url or MODEL_API_BASE_URL")


def resolve_headers(args: argparse.Namespace, base_url: str) -> dict[str, str]:
    raw_headers = parse_json_object(
        args.extra_headers_json, argument_name="--extra-headers-json"
    )
    headers = {str(key): str(value) for key, value in raw_headers.items()}
    headers.setdefault("Content-Type", "application/json")
    key = os.environ.get(args.api_key_env, "")
    is_local = base_url.startswith(("http://127.0.0.1", "http://localhost"))
    if key:
        headers.setdefault("Authorization", f"Bearer {key}")
    elif is_local:
        headers.setdefault("Authorization", "Bearer EMPTY")
    else:
        raise ValueError(f"environment variable {args.api_key_env!r} is not set")
    return headers


def output_path(run_root: Path, shard_id: int, num_shards: int) -> Path:
    if num_shards == 1:
        return run_root / "responses.partial.jsonl"
    return run_root / "shards" / f"shard-{shard_id:05d}-of-{num_shards:05d}.jsonl"


def load_existing_successes(run_root: Path) -> set[str]:
    successful: set[str] = set()
    paths = sorted((run_root / "shards").glob("shard-*.jsonl"))
    partial_path = run_root / "responses.partial.jsonl"
    if partial_path.exists():
        paths.append(partial_path)
    for path in paths:
        latest: dict[str, dict[str, Any]] = {}
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sample_id = record.get("sample_id")
                if sample_id:
                    latest[str(sample_id)] = record
        for sample_id, record in latest.items():
            if record.get("status") == "ok" and record.get("parsed_answer") is not None:
                successful.add(sample_id)
    return successful


def create_run_config(run_root: Path, config: dict[str, Any]) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    path = run_root / "run_config.json"
    comparable = {key: value for key, value in config.items() if key != "created_at"}
    encoded = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        existing = None
        for _ in range(100):
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                break
            except (json.JSONDecodeError, OSError):
                time.sleep(0.05)
        if existing is None:
            raise RuntimeError(f"existing run configuration is unreadable: {path}")
        existing_comparable = {
            key: value for key, value in existing.items() if key != "created_at"
        }
        if existing_comparable != comparable:
            raise ValueError(
                f"run configuration conflicts with existing {path}; use a new --run-root"
            )
        return
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(encoded)


def base_record(
    args: argparse.Namespace,
    sample: BenchmarkSample,
) -> dict[str, Any]:
    record = {
        "run_name": args.run_name,
        "model": args.model,
        "backend": args.backend,
        **sample.metadata(),
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
        },
    }
    if args.num_shards > 1:
        record.update({"shard_id": args.shard_id, "num_shards": args.num_shards})
    return record


async def evaluate_sample(
    *,
    client: httpx.AsyncClient,
    endpoint: str,
    args: argparse.Namespace,
    sample: BenchmarkSample,
    extra_body: dict[str, Any],
) -> dict[str, Any]:
    messages = build_messages(
        sample.prompt,
        image_data_url(sample.image_bytes, sample.image_mime_type),
        image_position=args.image_position,
    )
    payload = build_payload(
        model=args.model,
        messages=messages,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        extra_body=extra_body,
    )
    record = base_record(args, sample)
    attempt_errors: list[str] = []
    prior_response_attempts: list[dict[str, Any]] = []
    total_started = time.perf_counter()

    for attempt in range(1, args.max_retries + 2):
        request_started = time.perf_counter()
        try:
            response = await post_chat_completion(client, endpoint, payload)
            request_latency = time.perf_counter() - request_started
            text = extract_response_text(response)
            reasoning = extract_reasoning_text(response)
            if not text.strip():
                prior_response_attempts.append(
                    {
                        "attempt": attempt,
                        "response_text": text,
                        "reasoning_text": reasoning,
                        "finish_reason": response_finish_reason(response),
                        "usage": response.get("usage"),
                        "response_id": response.get("id"),
                        "parse_status": "empty_response",
                    }
                )
                raise RequestFailure("model response content was empty", retryable=True)
            parsed, parse_status = parse_answer(
                text,
                allow_integer_fallback=args.allow_integer_fallback,
            )
            finish_reason = response_finish_reason(response)
            if finish_reason == "length" and parsed is None:
                parse_status = "truncated_no_valid_answer"
            if (
                parsed is None
                and args.retry_parse_failures
                and attempt <= args.max_retries
            ):
                prior_response_attempts.append(
                    {
                        "attempt": attempt,
                        "response_text": text,
                        "reasoning_text": reasoning,
                        "finish_reason": finish_reason,
                        "usage": response.get("usage"),
                        "response_id": response.get("id"),
                        "parse_status": parse_status,
                    }
                )
                raise RequestFailure(
                    f"unparseable model response: {parse_status}",
                    retryable=True,
                )
            return {
                **record,
                "status": "ok",
                "created_at": utc_now(),
                "attempts": attempt,
                "latency_seconds": round(time.perf_counter() - total_started, 4),
                "last_request_latency_seconds": round(request_latency, 4),
                "response_text": text,
                "reasoning_text": reasoning,
                "parsed_answer": parsed,
                "parse_status": parse_status,
                "correct": parsed == sample.answer,
                "finish_reason": finish_reason,
                "usage": response.get("usage"),
                "response_id": response.get("id"),
                "attempt_errors": attempt_errors,
                "prior_response_attempts": prior_response_attempts,
                "error": None,
            }
        except RequestFailure as exc:
            attempt_errors.append(str(exc))
            if not exc.retryable or attempt > args.max_retries:
                break
            delay = exc.retry_after_seconds
            if delay is None:
                delay = min(
                    args.retry_backoff_max, args.retry_backoff * (2 ** (attempt - 1))
                )
                delay += random.uniform(0.0, args.retry_jitter)
            await asyncio.sleep(min(delay, args.retry_backoff_max))
        except (ValueError, KeyError, TypeError) as exc:
            attempt_errors.append(f"invalid response schema: {exc}")
            if attempt > args.max_retries:
                break
            delay = min(
                args.retry_backoff_max, args.retry_backoff * (2 ** (attempt - 1))
            )
            await asyncio.sleep(delay + random.uniform(0.0, args.retry_jitter))

    return {
        **record,
        "status": "request_error",
        "created_at": utc_now(),
        "attempts": len(attempt_errors),
        "latency_seconds": round(time.perf_counter() - total_started, 4),
        "last_request_latency_seconds": None,
        "response_text": "",
        "reasoning_text": "",
        "parsed_answer": None,
        "parse_status": "request_error",
        "correct": False,
        "finish_reason": None,
        "usage": None,
        "response_id": None,
        "attempt_errors": attempt_errors,
        "prior_response_attempts": prior_response_attempts,
        "error": attempt_errors[-1] if attempt_errors else "unknown request error",
    }


async def run(args: argparse.Namespace) -> int:
    load_env_file(args.env_file)
    extra_body = parse_json_object(
        args.extra_body_json, argument_name="--extra-body-json"
    )
    dataset = load_benchmark_dataset(
        dataset_name=args.dataset,
        split=args.split,
        data_files=args.data_files,
        revision=args.revision,
        cache_dir=args.cache_dir,
    )
    indices = selected_indices(
        len(dataset),
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        limit=args.limit,
    )

    if args.dry_run:
        for index in indices:
            sample = load_sample(
                dataset, index, verify_image_hash=not args.no_verify_image_hash
            )
            messages = build_messages(
                sample.prompt,
                image_data_url(sample.image_bytes, sample.image_mime_type),
                image_position=args.image_position,
            )
            build_payload(
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                extra_body=extra_body,
            )
        report = {
            "status": "dry_run_ok",
            "dataset_rows": len(dataset),
            "validated_rows": len(indices),
        }
        if args.num_shards > 1:
            report.update({"shard_id": args.shard_id, "num_shards": args.num_shards})
        print(json.dumps(report, indent=2))
        return 0

    base_url = resolve_base_url(args)
    endpoint = chat_completions_url(base_url)
    headers = resolve_headers(args, base_url)
    run_root = Path(args.run_root).expanduser().resolve()
    config = {
        "run_name": args.run_name,
        "backend": args.backend,
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "data_files": args.data_files,
        "revision": args.revision,
        "base_url": base_url,
        "num_shards": args.num_shards,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "image_position": args.image_position,
        "extra_body": extra_body,
        "extra_header_names": sorted(headers),
        "strict_final_answer_tag": not args.allow_integer_fallback,
        "retry_parse_failures": args.retry_parse_failures,
        "created_at": utc_now(),
    }
    create_run_config(run_root, config)
    shard_path = output_path(run_root, args.shard_id, args.num_shards)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    existing = set() if args.overwrite else load_existing_successes(run_root)

    todo: list[int] = []
    for index in indices:
        sample_id = str(dataset[index]["sample_id"])
        if sample_id not in existing:
            todo.append(index)
    print(
        json.dumps(
            {
                "run_root": str(run_root),
                "output": str(shard_path),
                "dataset_rows": len(dataset),
                "selected_rows": len(indices),
                "skipped_existing": len(indices) - len(todo),
                "pending_rows": len(todo),
                "concurrency": args.concurrency,
                "endpoint": endpoint,
            },
            indent=2,
        ),
        flush=True,
    )
    if not todo:
        return 0

    queue: asyncio.Queue[int | None] = asyncio.Queue()
    results: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for index in todo:
        queue.put_nowait(index)
    worker_count = min(args.concurrency, len(todo))
    for _ in range(worker_count):
        queue.put_nowait(None)

    timeout = httpx.Timeout(
        args.timeout, connect=min(args.connect_timeout, args.timeout)
    )
    limits = httpx.Limits(
        max_connections=max(worker_count, 1),
        max_keepalive_connections=max(worker_count, 1),
    )

    async with httpx.AsyncClient(
        headers=headers, timeout=timeout, limits=limits
    ) as client:

        async def worker() -> None:
            while True:
                index = await queue.get()
                try:
                    if index is None:
                        return
                    try:
                        sample = load_sample(
                            dataset,
                            index,
                            verify_image_hash=not args.no_verify_image_hash,
                        )
                        result = await evaluate_sample(
                            client=client,
                            endpoint=endpoint,
                            args=args,
                            sample=sample,
                            extra_body=extra_body,
                        )
                    except Exception as exc:  # noqa: BLE001 - isolate row-level data failures
                        row = dataset[index]
                        result = {
                            "run_name": args.run_name,
                            "model": args.model,
                            "backend": args.backend,
                            "dataset_index": index,
                            "sample_id": str(row.get("sample_id", f"index-{index}")),
                            "image_width": row.get("image_width"),
                            "image_height": row.get("image_height"),
                            "image_sha256": row.get("image_sha256"),
                            "target_class": row.get("target_class"),
                            "target_class_slug": row.get("target_class_slug"),
                            "class_definition": row.get("class_definition"),
                            "question": row.get("question"),
                            "prompt": row.get("prompt"),
                            "answer": row.get("answer"),
                            "status": "data_error",
                            "created_at": utc_now(),
                            "attempts": 0,
                            "response_text": "",
                            "reasoning_text": "",
                            "parsed_answer": None,
                            "parse_status": "data_error",
                            "correct": False,
                            "usage": None,
                            "attempt_errors": [],
                            "prior_response_attempts": [],
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                        if args.num_shards > 1:
                            result.update(
                                {
                                    "shard_id": args.shard_id,
                                    "num_shards": args.num_shards,
                                }
                            )
                    await results.put(result)
                finally:
                    queue.task_done()

        workers = [asyncio.create_task(worker()) for _ in range(worker_count)]
        completed = errors = 0
        with shard_path.open("a", encoding="utf-8") as handle:
            for ordinal in range(1, len(todo) + 1):
                result = await results.get()
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                if result["status"] == "ok":
                    completed += 1
                else:
                    errors += 1
                print(
                    f"[{ordinal}/{len(todo)}] {result['sample_id']} {result['status']} "
                    f"pred={result.get('parsed_answer')} answer={result.get('answer')}",
                    flush=True,
                )
        await queue.join()
        await asyncio.gather(*workers)

    print(
        json.dumps(
            {"ok": completed, "errors": errors, "output": str(shard_path)}, indent=2
        )
    )
    return 2 if args.fail_on_errors and errors else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="adopd/DocCount")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--data-files",
        nargs="+",
        default=None,
        help="Local Parquet paths or glob patterns.",
    )
    parser.add_argument("--revision", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--backend", choices=["api", "vllm"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default="MODEL_API_KEY")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--extra-body-json", default=None)
    parser.add_argument("--extra-headers-json", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument(
        "--image-position", choices=["before", "after"], default="before"
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--connect-timeout", type=float, default=30.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-backoff", type=float, default=2.0)
    parser.add_argument("--retry-backoff-max", type=float, default=60.0)
    parser.add_argument("--retry-jitter", type=float, default=0.5)
    parser.add_argument("--retry-parse-failures", action="store_true")
    parser.add_argument("--allow-integer-fallback", action="store_true")
    parser.add_argument("--no-verify-image-hash", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fail-on-errors", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.concurrency <= 0:
        parser.error("--concurrency must be positive")
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    if not args.dry_run and (not args.run_name or not args.run_root):
        parser.error("--run-name and --run-root are required unless --dry-run is used")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())

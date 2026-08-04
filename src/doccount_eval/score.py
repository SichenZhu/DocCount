# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

"""Merge DocCount response logs and compute exact-count accuracy."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .dataset import benchmark_metadata, load_benchmark_dataset
from .protocol import parse_answer


def load_latest_responses(run_root: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    paths = sorted((run_root / "shards").glob("shard-*.jsonl"))
    partial_path = run_root / "responses.partial.jsonl"
    if partial_path.exists():
        paths.append(partial_path)
    if not paths and (run_root / "responses.jsonl").exists():
        paths = [run_root / "responses.jsonl"]
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sample_id = record.get("sample_id")
                if sample_id:
                    latest[str(sample_id)] = record
    return latest


def score_records(
    rows: Iterable[dict[str, Any]],
    responses: dict[str, dict[str, Any]],
    *,
    allow_integer_fallback: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by_class: dict[str, Counter[str]] = defaultdict(Counter)
    status_counts: Counter[str] = Counter()
    parse_counts: Counter[str] = Counter()
    merged: list[dict[str, Any]] = []
    latencies: list[float] = []
    usage_totals: Counter[str] = Counter()
    total = correct = answered = missing = request_errors = parse_failures = 0

    benchmark_rows = list(rows)
    benchmark_ids = {str(row["sample_id"]) for row in benchmark_rows}
    for row in benchmark_rows:
        total += 1
        sample_id = str(row["sample_id"])
        class_slug = str(row["target_class_slug"])
        answer = int(row["answer"])
        by_class[class_slug]["total"] += 1
        response = responses.get(sample_id)

        if response is None:
            status = "missing_response"
            parsed = None
            parse_status = "missing_response"
            missing += 1
        else:
            status = str(response.get("status", "unknown"))
            if status == "ok":
                parsed, parse_status = parse_answer(
                    str(
                        response.get("response_text") or response.get("raw_text") or ""
                    ),
                    allow_integer_fallback=allow_integer_fallback,
                )
                if response.get("finish_reason") == "length" and parsed is None:
                    parse_status = "truncated_no_valid_answer"
            else:
                parsed = None
                parse_status = status
                if status in {"request_error", "data_error"}:
                    request_errors += 1
            latency = response.get("latency_seconds")
            if isinstance(latency, (int, float)):
                latencies.append(float(latency))
            usage = response.get("usage")
            if isinstance(usage, dict):
                for key, value in usage.items():
                    if isinstance(value, int):
                        usage_totals[key] += value

        is_correct = parsed == answer
        if parsed is not None:
            answered += 1
            by_class[class_slug]["answered"] += 1
        elif status == "ok":
            parse_failures += 1
            by_class[class_slug]["parse_failed"] += 1
        if is_correct:
            correct += 1
            by_class[class_slug]["correct"] += 1
        if status == "missing_response":
            by_class[class_slug]["missing"] += 1
        elif status in {"request_error", "data_error"}:
            by_class[class_slug]["request_error"] += 1
        status_counts[status] += 1
        parse_counts[parse_status] += 1

        merged_record = {
            **(response or {}),
            **row,
            "status": status,
            "parsed_answer": parsed,
            "parse_status": parse_status,
            "correct": is_correct,
        }
        merged_record.setdefault("response_text", "")
        merged_record.setdefault("reasoning_text", "")
        merged_record.setdefault("usage", None)
        merged_record.setdefault("error", None)
        merged.append(merged_record)

    class_summary: dict[str, dict[str, Any]] = {}
    for class_slug, counts in sorted(by_class.items()):
        class_total = counts["total"]
        class_answered = counts["answered"]
        class_summary[class_slug] = {
            "correct": counts["correct"],
            "answered": class_answered,
            "total": class_total,
            "accuracy_all": counts["correct"] / class_total if class_total else 0.0,
            "accuracy_answered": counts["correct"] / class_answered
            if class_answered
            else 0.0,
            "missing": counts["missing"],
            "request_error": counts["request_error"],
            "parse_failed": counts["parse_failed"],
        }
    summary = {
        "total": total,
        "responses_seen": len(responses),
        "unexpected_responses": len(set(responses).difference(benchmark_ids)),
        "answered": answered,
        "correct": correct,
        "exact_accuracy_all": correct / total if total else 0.0,
        "exact_accuracy_answered": correct / answered if answered else 0.0,
        "valid_answer_rate": answered / total if total else 0.0,
        "missing_response": missing,
        "request_error": request_errors,
        "parse_failed": parse_failures,
        "status_counts": dict(status_counts),
        "parse_status_counts": dict(parse_counts),
        "latency_seconds": {
            "mean": statistics.fmean(latencies) if latencies else None,
            "median": statistics.median(latencies) if latencies else None,
        },
        "usage_totals": dict(usage_totals),
        "by_class": class_summary,
    }
    return summary, merged


def summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# DocCount Evaluation",
        "",
        f"- Correct: **{summary['correct']} / {summary['total']}**",
        f"- Exact-count accuracy: **{summary['exact_accuracy_all']:.2%}**",
        f"- Valid answer rate: **{summary['valid_answer_rate']:.2%}**",
        f"- Missing responses: **{summary['missing_response']}**",
        f"- Request/data errors: **{summary['request_error']}**",
        f"- Parse failures: **{summary['parse_failed']}**",
        "",
        "## Per Class",
        "",
        "| Class | Correct | Answered | Total | Accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, values in summary["by_class"].items():
        lines.append(
            f"| {name} | {values['correct']} | {values['answered']} | "
            f"{values['total']} | {values['accuracy_all']:.2%} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--dataset", default="adopd/DocCount")
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-files", nargs="+", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--allow-integer-fallback", action="store_true")
    args = parser.parse_args()

    run_root = Path(args.run_root).expanduser().resolve()
    dataset = load_benchmark_dataset(
        dataset_name=args.dataset,
        split=args.split,
        data_files=args.data_files,
        revision=args.revision,
        cache_dir=args.cache_dir,
    )
    rows = benchmark_metadata(dataset)
    responses = load_latest_responses(run_root)
    summary, merged = score_records(
        rows,
        responses,
        allow_integer_fallback=args.allow_integer_fallback,
    )
    config_path = run_root / "run_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        summary["run_name"] = config.get("run_name")
        summary["model"] = config.get("model")
        summary["backend"] = config.get("backend")

    score_dir = run_root / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    with (run_root / "responses.jsonl").open("w", encoding="utf-8") as handle:
        for record in merged:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (score_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (score_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

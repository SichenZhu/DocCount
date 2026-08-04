# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

"""Load and validate the public DocCount dataset."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_COLUMNS = {
    "sample_id",
    "image",
    "image_width",
    "image_height",
    "image_sha256",
    "target_class",
    "target_class_slug",
    "class_definition",
    "question",
    "prompt",
    "answer",
}


@dataclass(frozen=True)
class BenchmarkSample:
    dataset_index: int
    sample_id: str
    image_bytes: bytes
    image_name: str
    image_mime_type: str
    image_width: int
    image_height: int
    image_sha256: str
    target_class: str
    target_class_slug: str
    class_definition: str
    question: str
    prompt: str
    answer: int

    def metadata(self) -> dict[str, Any]:
        return {
            "dataset_index": self.dataset_index,
            "sample_id": self.sample_id,
            "image_name": self.image_name,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "image_sha256": self.image_sha256,
            "target_class": self.target_class,
            "target_class_slug": self.target_class_slug,
            "class_definition": self.class_definition,
            "question": self.question,
            "prompt": self.prompt,
            "answer": self.answer,
        }


def load_benchmark_dataset(
    *,
    dataset_name: str,
    split: str,
    data_files: Sequence[str] | None = None,
    revision: str | None = None,
    cache_dir: str | None = None,
):
    from datasets import Image, load_dataset

    if data_files:
        expanded = _expand_data_files(data_files)
        if not expanded:
            raise FileNotFoundError(f"no Parquet files matched: {list(data_files)}")
        dataset = load_dataset(
            "parquet",
            data_files={split: expanded},
            split=split,
            cache_dir=cache_dir,
        )
    else:
        dataset = load_dataset(
            dataset_name,
            split=split,
            revision=revision,
            cache_dir=cache_dir,
        )
    missing = REQUIRED_COLUMNS.difference(dataset.column_names)
    if missing:
        raise ValueError(f"dataset is missing required columns: {sorted(missing)}")
    return dataset.cast_column("image", Image(decode=False))


def load_sample(
    dataset: Any, index: int, *, verify_image_hash: bool = True
) -> BenchmarkSample:
    row = dataset[index]
    image = row["image"]
    if not isinstance(image, dict):
        raise TypeError(f"row {index} image must be an encoded Image mapping")
    image_bytes = image.get("bytes")
    image_path = image.get("path")
    if image_bytes is None and image_path:
        image_bytes = Path(image_path).read_bytes()
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError(f"row {index} has no encoded image bytes")

    expected_hash = str(row["image_sha256"])
    actual_hash = hashlib.sha256(image_bytes).hexdigest()
    if verify_image_hash and actual_hash != expected_hash:
        raise ValueError(
            f"row {index} image hash mismatch: expected {expected_hash}, got {actual_hash}"
        )
    image_name = str(image_path or f"{row['sample_id']}.jpg")
    return BenchmarkSample(
        dataset_index=index,
        sample_id=str(row["sample_id"]),
        image_bytes=image_bytes,
        image_name=Path(image_name).name,
        image_mime_type=_detect_mime_type(image_bytes, image_name),
        image_width=int(row["image_width"]),
        image_height=int(row["image_height"]),
        image_sha256=expected_hash,
        target_class=str(row["target_class"]),
        target_class_slug=str(row["target_class_slug"]),
        class_definition=str(row["class_definition"]),
        question=str(row["question"]),
        prompt=str(row["prompt"]),
        answer=int(row["answer"]),
    )


def benchmark_metadata(dataset: Any) -> list[dict[str, Any]]:
    metadata_dataset = dataset.remove_columns(["image"])
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(metadata_dataset):
        rows.append(
            {
                "dataset_index": index,
                "sample_id": str(row["sample_id"]),
                "image_width": int(row["image_width"]),
                "image_height": int(row["image_height"]),
                "image_sha256": str(row["image_sha256"]),
                "target_class": str(row["target_class"]),
                "target_class_slug": str(row["target_class_slug"]),
                "class_definition": str(row["class_definition"]),
                "question": str(row["question"]),
                "prompt": str(row["prompt"]),
                "answer": int(row["answer"]),
            }
        )
    return rows


def selected_indices(
    total: int, *, shard_id: int, num_shards: int, limit: int = 0
) -> list[int]:
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if not 0 <= shard_id < num_shards:
        raise ValueError("shard_id must be in [0, num_shards)")
    indices = list(range(shard_id, total, num_shards))
    return indices[:limit] if limit > 0 else indices


def _expand_data_files(patterns: Iterable[str]) -> list[str]:
    paths: list[str] = []
    for pattern in patterns:
        path = Path(pattern).expanduser()
        if any(char in str(path) for char in "*?["):
            paths.extend(
                str(match.resolve()) for match in sorted(path.parent.glob(path.name))
            )
        elif path.exists():
            paths.append(str(path.resolve()))
    return paths


def _detect_mime_type(image_bytes: bytes, image_name: str) -> str:
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    suffix = Path(image_name).suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    raise ValueError(f"unsupported image encoding for {image_name}")

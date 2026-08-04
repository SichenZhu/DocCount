# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

from doccount_eval.score import score_records


def benchmark_row(sample_id, answer, class_slug="table"):
    return {
        "dataset_index": int(sample_id),
        "sample_id": sample_id,
        "target_class_slug": class_slug,
        "answer": answer,
    }


def test_score_uses_full_benchmark_denominator():
    rows = [benchmark_row("0", 2), benchmark_row("1", 3), benchmark_row("2", 4)]
    responses = {
        "0": {"status": "ok", "response_text": "why\n<answer>2</answer>"},
        "1": {"status": "ok", "response_text": "3"},
    }
    summary, merged = score_records(rows, responses)
    assert summary["total"] == 3
    assert summary["correct"] == 1
    assert summary["exact_accuracy_all"] == 1 / 3
    assert summary["parse_failed"] == 1
    assert summary["missing_response"] == 1
    assert len(merged) == 3

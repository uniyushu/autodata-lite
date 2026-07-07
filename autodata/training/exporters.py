from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable
from autodata.core.schemas import AttemptRecord, GeneratedExample, RunResult


def load_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    items = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_sft_rows(accepted_samples: list[dict]) -> list[dict]:
    rows = []
    for sample in accepted_samples:
        rows.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Context:\n{sample['context']}\n\nQuestion:\n{sample['question']}",
                    },
                    {"role": "assistant", "content": sample["reference_answer"]},
                ],
                "metadata": {
                    "run_id": sample.get("run_id"),
                    "source_document_id": sample.get("source_document_id"),
                    "scores": sample.get("scores"),
                    "question_type": sample.get("question_type"),
                    "reasoning_tags": sample.get("reasoning_tags", []),
                },
            }
        )
    return rows


def export_grpo_rows(accepted_samples: list[dict]) -> list[dict]:
    rows = []
    for sample in accepted_samples:
        rows.append(
            {
                "prompt": f"Context:\n{sample['context']}\n\nQuestion:\n{sample['question']}",
                "reference_answer": sample["reference_answer"],
                "rubric": sample["rubric"],
                "metadata": {
                    "run_id": sample.get("run_id"),
                    "source_document_id": sample.get("source_document_id"),
                    "scores": sample.get("scores"),
                },
            }
        )
    return rows


def export_dpo_rows(attempts: list[dict]) -> list[dict]:
    rows = []
    for attempt in attempts:
        if not attempt.get("decision", {}).get("accepted"):
            continue
        example = attempt.get("example")
        weak_outputs = attempt.get("weak_outputs", [])
        strong_outputs = attempt.get("strong_outputs", [])
        weak_judgments = attempt.get("weak_judgments", [])
        strong_judgments = attempt.get("strong_judgments", [])
        if not example or not weak_outputs or not strong_outputs or not weak_judgments or not strong_judgments:
            continue

        chosen_j = max(strong_judgments, key=lambda j: j["total_score"])
        rejected_j = min(weak_judgments, key=lambda j: j["total_score"])
        chosen = strong_outputs[chosen_j["rollout_index"]]["answer"]
        rejected = weak_outputs[rejected_j["rollout_index"]]["answer"]

        rows.append(
            {
                "prompt": f"Context:\n{example['context']}\n\nQuestion:\n{example['question']}",
                "chosen": chosen,
                "rejected": rejected,
                "metadata": {
                    "run_id": attempt.get("run_id"),
                    "source_document_id": attempt.get("source_document_id"),
                    "chosen_score": chosen_j["total_score"],
                    "rejected_score": rejected_j["total_score"],
                },
            }
        )
    return rows


def export_sft(input_dir: str | Path, output: str | Path) -> int:
    rows = export_sft_rows(load_jsonl(Path(input_dir) / "accepted_samples.jsonl"))
    write_jsonl(output, rows)
    return len(rows)


def export_grpo(input_dir: str | Path, output: str | Path) -> int:
    rows = export_grpo_rows(load_jsonl(Path(input_dir) / "accepted_samples.jsonl"))
    write_jsonl(output, rows)
    return len(rows)


def export_dpo(input_dir: str | Path, output: str | Path) -> int:
    rows = export_dpo_rows(load_jsonl(Path(input_dir) / "attempts.jsonl"))
    write_jsonl(output, rows)
    return len(rows)

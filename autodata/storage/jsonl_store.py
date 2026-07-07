from __future__ import annotations

import json
from pathlib import Path
from autodata.core.schemas import AttemptRecord, RunResult


class JsonlStore:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _append(self, name: str, obj: dict) -> None:
        path = self.output_dir / name
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    async def save_attempt(self, run_id: str, document_id: str, attempt: AttemptRecord) -> None:
        record = attempt.model_dump(mode="json")
        record["run_id"] = run_id
        record["source_document_id"] = document_id
        self._append("attempts.jsonl", record)

    async def save_result(self, result: RunResult) -> None:
        self._append("runs.jsonl", result.model_dump(mode="json"))
        pretty = self.output_dir / f"run_result_{result.source_document_id}.json"
        pretty.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        if result.accepted and result.final_example:
            item = result.final_example.model_dump(mode="json")
            item["run_id"] = result.run_id
            item["source_document_id"] = result.source_document_id
            item["scores"] = result.final_decision.summary.model_dump(mode="json")
            self._append("accepted_samples.jsonl", item)
        else:
            self._append("rejected_runs.jsonl", result.model_dump(mode="json"))

# Autodata Lite

A runnable Python implementation of an **Agentic Self-Instruct / Autodata-style** synthetic data generation loop.

It creates training examples from source documents by running this loop:

```text
source document
  -> Challenger generates context / question / reference answer / rubric
  -> Quality Verifier checks leakage, rubric, and question quality
  -> Weak Solver answers several times
  -> Strong Solver answers several times
  -> Rubric Judge scores each answer
  -> Acceptance logic checks quality + weak/strong gap
  -> failed attempts become feedback for the next generation round
```

The package includes:

- runnable mock mode, no API key required
- OpenAI-compatible async LLM client
- Pydantic schemas
- YAML config
- CLI commands
- JSONL artifact storage
- SFT / DPO / GRPO export utilities
- basic tests

## Install

```bash
cd autodata_lite
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Run with mock models

```bash
cat > /tmp/demo_doc.txt <<'TXT'
The system uses a weak solver and a strong solver to evaluate generated questions.
A good generated question should be difficult enough that the weak solver struggles,
but answerable enough that the strong solver succeeds. Accepted samples must pass
quality verification and have a sufficient strong-weak score gap.
TXT

autodata run-one \
  --config configs/mock.yaml \
  --input /tmp/demo_doc.txt \
  --doc-id demo_001 \
  --output-dir outputs/demo
```

Expected output files:

```text
outputs/demo/runs.jsonl
outputs/demo/attempts.jsonl
outputs/demo/accepted_samples.jsonl
outputs/demo/rejected_runs.jsonl
outputs/demo/run_result_demo_001.json
```

## Run with an OpenAI-compatible endpoint

1. Copy `.env.example` to `.env` and export the variables, or export them directly:

```bash
export OPENAI_COMPATIBLE_API_KEY=...
export OPENAI_COMPATIBLE_BASE_URL=https://api.openai.com/v1
```

2. Edit `configs/openai_compatible.yaml` model names.

3. Run:

```bash
autodata run-one \
  --config configs/openai_compatible.yaml \
  --input ./data/paper.txt \
  --doc-id paper_001 \
  --output-dir outputs/paper_001
```

## Export datasets

```bash
autodata export-sft --input-dir outputs/demo --output outputs/demo/sft.jsonl
autodata export-dpo --input-dir outputs/demo --output outputs/demo/dpo.jsonl
autodata export-grpo --input-dir outputs/demo --output outputs/demo/grpo.jsonl
```

## Run tests

```bash
pytest -q
```

## Key files

```text
autodata/core/schemas.py           data contracts
autodata/llm/base.py               LLM interface
autodata/llm/mock.py               deterministic mock models
autodata/llm/openai_compatible.py  OpenAI-compatible model client
autodata/agents/*.py               Challenger / verifier / solvers / judge
autodata/pipeline/acceptance.py    weak/strong gap acceptance rules
autodata/pipeline/orchestrator.py  main generation loop
autodata/storage/jsonl_store.py    artifact persistence
autodata/training/exporters.py     SFT / DPO / GRPO export
autodata/cli.py                    command line interface
```

## Notes

This is designed as a clean MVP codebase. For production use, add a real job queue, database-backed repositories, dashboard, human review, deduplication at scale, and stronger security checks for sensitive domains.

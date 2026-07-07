from __future__ import annotations

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

from autodata.core.config import load_config
from autodata.core.schemas import SourceDocument
from autodata.llm.factory import build_llm_client
from autodata.pipeline.build import build_orchestrator

app = FastAPI(title="Autodata Lite API")


class RunRequest(BaseModel):
    config_path: str = "configs/mock.yaml"
    doc_id: str
    text: str
    title: str | None = None
    output_dir: str | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/runs")
async def create_run(req: RunRequest):
    cfg = load_config(req.config_path)
    llm = build_llm_client(cfg)
    orchestrator = build_orchestrator(cfg, llm, req.output_dir)
    doc = SourceDocument(id=req.doc_id, domain=cfg.domain, title=req.title, text=req.text)
    result = await orchestrator.run_document(doc)
    return result.model_dump(mode="json")

import pytest
from autodata.core.config import load_config
from autodata.core.schemas import SourceDocument
from autodata.llm.factory import build_llm_client
from autodata.pipeline.build import build_orchestrator


@pytest.mark.asyncio
async def test_mock_orchestrator_accepts(tmp_path):
    cfg = load_config("configs/mock.yaml")
    llm = build_llm_client(cfg)
    orch = build_orchestrator(cfg, llm, str(tmp_path))
    doc = SourceDocument(id="doc", text="Weak and strong solvers evaluate generated samples.")
    result = await orch.run_document(doc)
    assert result.accepted is True
    assert result.final_decision.summary.gap is not None
    assert (tmp_path / "accepted_samples.jsonl").exists()

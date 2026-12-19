from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.agent.orchestrator import DataAnalysisOrchestrator
from src.agent.state import AgentState
from src.llm.client import LLMResponse
from src.rag_retriever import DEFAULT_GLOSSARY_PATH, HybridMetricsRetriever
from src.sandbox.local_runner import LocalSubprocessRunner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_SALES_PATH = PROJECT_ROOT / "data" / "sample_sales.csv"


def _make_deterministic_embed_fn(doc_count: int):
    """Return a deterministic mock embed_fn that assigns distinct unit vectors."""
    calls: list[int] = []

    def _embed(texts: list[str]) -> np.ndarray:
        calls.append(len(texts))
        if len(texts) == doc_count:
            return np.eye(doc_count, dtype=np.float32)
        vec = np.full((len(texts), doc_count), 0.01, dtype=np.float32)
        for row_idx, txt in enumerate(texts):
            if "秒退" in txt or "转化" in txt or "cvr" in txt.lower():
                vec[row_idx, 6] = 0.95  # metric_ecom_qualified_cvr
                vec[row_idx, 4] = 0.40  # metric_ecom_net_roas
                vec[row_idx, 7] = 0.30  # metric_ecom_weighted_aov
            elif "roas" in txt.lower() or "广告" in txt:
                vec[row_idx, 4] = 0.95  # metric_ecom_net_roas
                vec[row_idx, 5] = 0.40  # metric_ecom_effective_cac
                vec[row_idx, 6] = 0.30  # metric_ecom_qualified_cvr
            else:
                vec[row_idx, 0] = 0.95  # metric_sales_valid_net_rev
                vec[row_idx, 1] = 0.40
        return vec

    return _embed, calls


def test_retrieve_outputs_bm25_vector_and_rrf_top3(tmp_path: Path) -> None:
    cache_file = tmp_path / "glossary_cache.npz"
    embed_fn, calls = _make_deterministic_embed_fn(doc_count=15)

    retriever = HybridMetricsRetriever(
        glossary_path=DEFAULT_GLOSSARY_PATH,
        cache_path=cache_file,
        embedding_model="test-mock-embed",
        embed_fn=embed_fn,
    )
    assert cache_file.is_file()
    assert calls == [15]

    out = retriever.retrieve("归因净 ROAS 有效广告回报率", top_k=3)
    assert len(out["results"]) == 3
    assert len(out["bm25_ranking"]) == 15
    assert len(out["vector_ranking"]) == 15
    assert len(out["rrf_ranking"]) == 15

    # Verify target doc ranks #1 across BM25, Vector, and RRF fusion
    assert out["bm25_ranking"][0][0] == "metric_ecom_net_roas"
    assert out["vector_ranking"][0][0] == "metric_ecom_net_roas"
    assert out["rrf_ranking"][0][0] == "metric_ecom_net_roas"
    assert out["results"][0]["id"] == "metric_ecom_net_roas"
    assert out["results"][0]["bm25_rank"] == 1
    assert out["results"][0]["vector_rank"] == 1

    print("\n[BM25 Top-3]  :", out["bm25_ranking"][:3])
    print("[Vector Top-3]:", out["vector_ranking"][:3])
    print("[RRF Top-3]   :", [(d["id"], d["rrf_score"]) for d in out["results"]])

    # Second initialization should hit .npz cache without re-embedding glossary
    retriever_cached = HybridMetricsRetriever(
        glossary_path=DEFAULT_GLOSSARY_PATH,
        cache_path=cache_file,
        embedding_model="test-mock-embed",
        embed_fn=embed_fn,
    )
    assert len(calls) == 2  # initial 15 docs + 1 query; cached init made 0 calls
    colloquial_out = retriever_cached.retrieve("把点进来就秒退的访客剔除后下单率是多少", top_k=3)
    assert "metric_ecom_qualified_cvr" in [d["id"] for d in colloquial_out["results"]]


def test_missing_embedding_config_raises_explicit_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.rag_retriever.settings.embedding_api_key", None)
    monkeypatch.setattr("src.rag_retriever.settings.embedding_model", None)
    with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
        HybridMetricsRetriever(
            glossary_path=DEFAULT_GLOSSARY_PATH,
            cache_path=tmp_path / "unused.npz",
        )


def test_orchestrator_use_rag_false_and_true(tmp_path: Path) -> None:
    csv_posix = SAMPLE_SALES_PATH.resolve().as_posix()
    recorded_prompts: list[str] = []

    def _fake_chat(messages: list[dict[str, Any]], temperature: float = 0.0) -> LLMResponse:
        recorded_prompts.append(messages[-1]["content"])
        return LLMResponse(
            content=(
                "Simple count.\n"
                "```python\n"
                "import pandas as pd\n"
                f'df = pd.read_csv("{csv_posix}")\n'
                'print(f"rows={len(df)}")\n'
                "```\n"
            ),
            prompt_tokens=100,
            completion_tokens=30,
            total_tokens=130,
            latency_ms=10.0,
        )

    mock_llm = MagicMock()
    mock_llm.chat.side_effect = _fake_chat

    # 1. Default use_rag=False: no RAG injection, empty retrieved_doc_ids
    orch_off = DataAnalysisOrchestrator(
        llm_client=mock_llm,
        runner=LocalSubprocessRunner(),
        max_retries=0,
        use_rag=False,
    )
    res_off = orch_off.run(
        csv_path=SAMPLE_SALES_PATH,
        question="统计总订单数",
        output_dir=tmp_path / "off",
    )
    assert res_off.final_state == AgentState.FINISHED
    assert res_off.retrieved_doc_ids == []
    assert "Verified Business Metric Definitions" not in recorded_prompts[0]

    # 2. use_rag=True: injects read-only glossary block & records retrieved_doc_ids
    embed_fn, _ = _make_deterministic_embed_fn(doc_count=15)
    retriever = HybridMetricsRetriever(
        glossary_path=DEFAULT_GLOSSARY_PATH,
        cache_path=tmp_path / "orch_cache.npz",
        embedding_model="test-mock-embed",
        embed_fn=embed_fn,
    )
    orch_on = DataAnalysisOrchestrator(
        llm_client=mock_llm,
        runner=LocalSubprocessRunner(),
        max_retries=0,
        use_rag=True,
        retriever=retriever,
        rag_top_k=3,
    )
    res_on = orch_on.run(
        csv_path=SAMPLE_SALES_PATH,
        question="归因净 ROAS 是多少",
        output_dir=tmp_path / "on",
    )
    assert res_on.final_state == AgentState.FINISHED
    assert len(res_on.retrieved_doc_ids) == 3
    assert "metric_ecom_net_roas" in res_on.retrieved_doc_ids
    assert "Verified Business Metric Definitions" in recorded_prompts[1]
    assert "metric_ecom_net_roas" in recorded_prompts[1]

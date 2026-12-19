from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from src.config import settings

DEFAULT_GLOSSARY_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "metrics_glossary.json"
_ASCII_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """Tokenize mixed English/identifier and Chinese text (word tokens + CJK bigrams)."""
    lowered = text.lower()
    tokens = _ASCII_RE.findall(lowered)
    for run in _CJK_RE.findall(lowered):
        tokens.extend([run] if len(run) == 1 else [run[i : i + 2] for i in range(len(run) - 1)])
    return tokens


def _doc_to_text(doc: dict[str, Any]) -> str:
    aliases = ", ".join(doc.get("aliases", []))
    return (
        f"{doc['metric_name']} | 别名: {aliases} | "
        f"表与字段: {doc['table_or_fields']} | 口径与公式: {doc['formula_and_rules']}"
    )


def format_rag_context(docs: list[dict[str, Any]]) -> str:
    """Format retrieved glossary entries into a concise read-only Markdown block."""
    return "\n".join(
        f"{i}. **[{d['id']}] {d['metric_name']}** (Aliases: {', '.join(d.get('aliases', []))})\n"
        f"   - Table/Fields: `{d['table_or_fields']}`\n"
        f"   - Formula & Rules: {d['formula_and_rules']}"
        for i, d in enumerate(docs, start=1)
    )


class HybridMetricsRetriever:
    """Minimal BM25 + OpenAI-compatible Embedding Cosine + RRF hybrid retriever."""

    def __init__(
        self,
        glossary_path: str | Path = DEFAULT_GLOSSARY_PATH,
        cache_path: str | Path | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        embedding_model: str | None = None,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
        rrf_k: int = 10,
    ) -> None:
        self.glossary_path = Path(glossary_path)
        self.cache_path = Path(cache_path) if cache_path else self.glossary_path.with_suffix(".embeddings.npz")
        self.embedding_model = embedding_model or settings.embedding_model
        self.rrf_k = rrf_k
        self._embed_fn = embed_fn
        self._client: OpenAI | None = None
        if self._embed_fn is None:
            resolved_key = api_key or settings.embedding_api_key
            resolved_url = base_url or settings.embedding_base_url
            if not resolved_key or not self.embedding_model:
                raise ValueError("Missing EMBEDDING_API_KEY or EMBEDDING_MODEL in configuration.")
            self._client = OpenAI(api_key=resolved_key, base_url=resolved_url)

        self.docs: list[dict[str, Any]] = json.loads(self.glossary_path.read_text(encoding="utf-8"))
        self.doc_texts = [_doc_to_text(d) for d in self.docs]
        self._tok_docs = [tokenize(t) for t in self.doc_texts]
        self._df: Counter[str] = Counter(t for toks in self._tok_docs for t in set(toks))
        self._avgdl = sum(len(t) for t in self._tok_docs) / max(len(self._tok_docs), 1)
        self._doc_vectors = self._load_or_build_vectors()

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        if self._embed_fn is not None:
            arr = np.asarray(self._embed_fn(texts), dtype=np.float32)
        else:
            assert self._client is not None and self.embedding_model is not None
            resp = self._client.embeddings.create(model=self.embedding_model, input=texts)
            arr = np.asarray([item.embedding for item in resp.data], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.where(norms == 0, 1.0, norms)

    def _load_or_build_vectors(self) -> np.ndarray:
        payload = json.dumps({"model": self.embedding_model or "custom", "texts": self.doc_texts}, ensure_ascii=False)
        fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if self.cache_path.is_file():
            cached = np.load(self.cache_path, allow_pickle=False)
            if str(cached["fingerprint"].item()) == fingerprint:
                return cached["embeddings"].astype(np.float32)
        vectors = self._embed_texts(self.doc_texts)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.cache_path, embeddings=vectors, fingerprint=np.array(fingerprint))
        return vectors

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        q_tokens = tokenize(query)
        n_docs = len(self._tok_docs)
        scores: list[float] = []
        for toks in self._tok_docs:
            tf_map, dl, score = Counter(toks), len(toks), 0.0
            for qt in q_tokens:
                df = self._df.get(qt, 0)
                if df:
                    idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                    tf = tf_map.get(qt, 0)
                    score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self._avgdl))
            scores.append(score)
        return scores

    def retrieve(self, query: str, top_k: int = 3) -> dict[str, Any]:
        """Run BM25 + Embedding cosine similarity + RRF fusion and return Top-K details."""
        bm25_scores = self._bm25_scores(query)
        vec_scores = (self._doc_vectors @ self._embed_texts([query])[0]).tolist()
        bm25_order = sorted(range(len(self.docs)), key=lambda i: bm25_scores[i], reverse=True)
        vec_order = sorted(range(len(self.docs)), key=lambda i: vec_scores[i], reverse=True)
        n_docs = len(self.docs)
        bm25_rank = {i: (r if bm25_scores[i] > 0 else n_docs) for r, i in enumerate(bm25_order, start=1)}
        vec_rank = {i: r for r, i in enumerate(vec_order, start=1)}
        rrf = {i: 1.0 / (self.rrf_k + bm25_rank[i]) + 1.0 / (self.rrf_k + vec_rank[i]) for i in range(n_docs)}
        rrf_order = sorted(range(n_docs), key=lambda i: rrf[i], reverse=True)
        return {
            "results": [
                {
                    **self.docs[i],
                    "rrf_score": round(rrf[i], 6),
                    "bm25_score": round(bm25_scores[i], 4),
                    "vector_score": round(float(vec_scores[i]), 4),
                    "bm25_rank": bm25_rank[i],
                    "vector_rank": vec_rank[i],
                }
                for i in rrf_order[:top_k]
            ],
            "bm25_ranking": [(self.docs[i]["id"], round(bm25_scores[i], 4)) for i in bm25_order],
            "vector_ranking": [(self.docs[i]["id"], round(float(vec_scores[i]), 4)) for i in vec_order],
            "rrf_ranking": [(self.docs[i]["id"], round(rrf[i], 6)) for i in rrf_order],
        }

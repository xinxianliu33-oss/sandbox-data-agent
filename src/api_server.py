from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.agent.orchestrator import DataAnalysisOrchestrator
from src.agent.state import AgentState, StepRecord
from src.config import settings
from src.llm.client import LLMClient
from src.rag_retriever import HybridMetricsRetriever
from src.sandbox.base import BaseRunner
from src.sandbox.docker_runner import DockerSandboxRunner
from src.sandbox.local_runner import LocalSubprocessRunner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALLOWED_DATA_DIRS = (
    (PROJECT_ROOT / "data").resolve(),
    (PROJECT_ROOT / "eval" / "datasets" / "files").resolve(),
    (PROJECT_ROOT / "runs" / "uploads").resolve(),
)

app = FastAPI(title="Sandbox Data Agent API", version="0.1.0")
_cached_retriever: HybridMetricsRetriever | None = None
_retriever_lock = threading.Lock()


class AnalyzeRequest(BaseModel):
    question: str = Field(..., min_length=1)
    csv_path: str = "data/sample_sales.csv"
    use_rag: bool = True
    max_retries: int | None = Field(default=None, ge=0, le=5)
    sandbox_timeout: int | None = Field(default=None, ge=5, le=120)
    runner: Literal["local", "docker"] = "local"


class _EventEmittingRetriever:
    """Thin proxy around HybridMetricsRetriever to emit a rag_retrieve SSE event."""

    def __init__(self, inner: HybridMetricsRetriever, emit: Callable[[dict[str, Any]], None]) -> None:
        self._inner, self._emit = inner, emit

    def retrieve(self, query: str, top_k: int = 3) -> dict[str, Any]:
        t0 = time.perf_counter()
        out = self._inner.retrieve(query, top_k=top_k)
        docs = out.get("results", [])
        keys = ("id", "metric_name", "table_or_fields", "formula_and_rules", "rrf_score")
        self._emit({
            "stage": "rag_retrieve",
            "content": "；".join(f"[{d['id']}] {d['metric_name']}" for d in docs) or "未召回相关口径",
            "meta": {
                "retrieved_doc_ids": [d["id"] for d in docs],
                "retrieved_docs": [{k: d.get(k, "") for k in keys} for d in docs],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            },
        })
        return out


def _get_retriever() -> HybridMetricsRetriever:
    global _cached_retriever
    if _cached_retriever is None:
        with _retriever_lock:
            if _cached_retriever is None:
                _cached_retriever = HybridMetricsRetriever()
    return _cached_retriever


def _err_resp(message: str, error_type: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"stage": "error", "content": message, "meta": {"error_type": error_type}})


def _resolve_csv_path(raw_path: str) -> Path:
    cleaned = raw_path.strip()
    if not cleaned:
        raise ValueError("csv_path cannot be empty.")
    raw = Path(cleaned)
    if ".." in raw.parts:
        raise ValueError("Invalid csv_path: path traversal ('..') is not allowed.")
    resolved = (raw if raw.is_absolute() else PROJECT_ROOT / raw).resolve()
    if resolved.suffix.lower() != ".csv":
        raise ValueError("Invalid csv_path: only .csv files are allowed.")
    if not any(resolved.is_relative_to(root) for root in ALLOWED_DATA_DIRS):
        raise ValueError("Invalid csv_path: path must be inside allowed data directories.")
    if not resolved.is_file():
        raise FileNotFoundError(f"CSV file not found: {raw_path}")
    return resolved


def _step_to_event(step: StepRecord) -> dict[str, Any] | None:
    if step.state == AgentState.PROFILING:
        return {"stage": "profiling", "content": step.thought, "meta": {"attempt": step.attempt, "latency_ms": step.latency_ms}}
    if step.state == AgentState.CODE_GEN:
        return {"stage": "code_gen", "content": step.code, "meta": {"attempt": step.attempt, "thought": step.thought, "tokens_used": step.tokens_used, "latency_ms": step.latency_ms}}
    if step.state == AgentState.AST_CHECK:
        msg = "; ".join(step.ast_violations) if step.ast_violations else "AST 静态安检通过（0 违规）"
        return {"stage": "ast_check", "content": msg, "meta": {"attempt": step.attempt, "ast_blocked": step.ast_blocked, "ast_violations": step.ast_violations, "latency_ms": step.latency_ms}}
    if step.state == AgentState.SANDBOX_RUN and step.exec_result is not None:
        r = step.exec_result
        return {"stage": "sandbox_exec", "content": r.stdout.strip() if r.success else r.stderr.strip(), "meta": {"attempt": step.attempt, "success": r.success, "returncode": r.returncode, "stdout": r.stdout, "stderr": r.stderr, "duration_ms": r.duration_ms, "timed_out": r.timed_out, "output_files": r.output_files}}
    if step.state == AgentState.REFLECTING:
        return {"stage": "self_heal", "content": f"第 {step.attempt} 轮执行失败，正在触发第 {step.attempt + 1} 次自愈重试...", "meta": {"attempt": step.attempt, "next_attempt": step.attempt + 1, "ast_blocked": step.ast_blocked, "ast_violations": step.ast_violations}}
    return None


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model": settings.model_name}


@app.post("/api/analyze/stream", response_model=None)
async def analyze_stream(req: AnalyzeRequest, request: Request) -> StreamingResponse | JSONResponse:
    if not req.question.strip():
        return _err_resp("question cannot be empty.", "ValueError")
    try:
        csv_file = _resolve_csv_path(req.csv_path)
    except (ValueError, FileNotFoundError) as exc:
        return _err_resp(str(exc), type(exc).__name__)

    runner: BaseRunner = LocalSubprocessRunner()
    if req.runner == "docker":
        docker_runner = DockerSandboxRunner(workspace_root=PROJECT_ROOT, timeout=req.sandbox_timeout or settings.sandbox_timeout)
        available, err_msg = docker_runner.check_availability()
        if not available:
            return _err_resp(f"Docker 沙箱不可用：{err_msg}", "DockerUnavailable")
        runner = docker_runner

    run_dir = (PROJECT_ROOT / "runs" / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}_{uuid4().hex[:6]}").resolve()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    cancelled = threading.Event()

    def _push(item: dict[str, Any] | None) -> None:
        if item is not None and cancelled.is_set():
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            pass

    def _worker() -> None:
        try:
            retriever = _EventEmittingRetriever(_get_retriever(), _push) if req.use_rag else None
            orchestrator = DataAnalysisOrchestrator(llm_client=LLMClient(), runner=runner, max_retries=req.max_retries, sandbox_timeout=req.sandbox_timeout, use_rag=req.use_rag, retriever=retriever)
            result = orchestrator.run(csv_path=csv_file, question=req.question.strip(), output_dir=run_dir, on_step=lambda s: _push(ev) if (ev := _step_to_event(s)) else None)
            _push({"stage": "final", "content": result.final_stdout.strip(), "meta": {"final_state": result.final_state.value, "output_files": result.output_files, "total_tokens": result.total_tokens, "total_latency_ms": result.total_latency_ms, "retries": max(0, len(result.steps) - 1), "retrieved_doc_ids": result.retrieved_doc_ids, "run_dir": str(run_dir), "error_message": result.error_message}})
        except Exception as exc:
            _push({"stage": "error", "content": str(exc), "meta": {"error_type": type(exc).__name__, "run_dir": str(run_dir)}})
        finally:
            _push(None)

    threading.Thread(target=_worker, daemon=True).start()

    async def _event_stream() -> AsyncIterator[str]:
        try:
            while True:
                if await request.is_disconnected():
                    cancelled.set()
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                if event is None:
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            cancelled.set()
            raise
        finally:
            cancelled.set()

    return StreamingResponse(_event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

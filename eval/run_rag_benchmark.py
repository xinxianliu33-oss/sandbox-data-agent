from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from eval.run_benchmark import _DeterministicLLMProxy
from eval.schemas import BenchmarkTask
from eval.verifier import verify_task
from src.agent.orchestrator import DataAnalysisOrchestrator
from src.llm.client import LLMClient
from src.rag_retriever import DEFAULT_GLOSSARY_PATH, HybridMetricsRetriever
from src.sandbox.ast_guard import ASTSecurityGuard
from src.sandbox.local_runner import LocalSubprocessRunner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAG_DATASET = PROJECT_ROOT / "eval" / "datasets" / "rag_metrics_benchmark.jsonl"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


class RagBenchmarkTask(BenchmarkTask):
    expected_doc_ids: list[str] = Field(default_factory=list)
    query_style: Literal["explicit", "colloquial"] = "explicit"


def load_rag_tasks(path: Path) -> list[RagBenchmarkTask]:
    tasks: list[RagBenchmarkTask] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            tasks.append(RagBenchmarkTask.model_validate_json(raw))
    return tasks


def _hit_at_k(expected: list[str], ranked_ids: list[str], k: int = 3) -> bool:
    return any(doc_id in ranked_ids[:k] for doc_id in expected)


def evaluate_retrieval_ablation(
    tasks: list[RagBenchmarkTask],
    retriever: HybridMetricsRetriever,
    top_k: int = 3,
) -> dict[str, Any]:
    """Compare Recall@K for BM25-only, Vector-only, and Hybrid (RRF)."""
    per_task: list[dict[str, Any]] = []
    for task in tasks:
        out = retriever.retrieve(task.question, top_k=top_k)
        bm25_positive_ids = [doc_id for doc_id, score in out["bm25_ranking"] if score > 0]
        vec_ids = [doc_id for doc_id, _ in out["vector_ranking"]]
        rrf_ids = [doc_id for doc_id, _ in out["rrf_ranking"]]

        per_task.append(
            {
                "task_id": task.task_id,
                "query_style": task.query_style,
                "expected_doc_ids": task.expected_doc_ids,
                "bm25_top3": bm25_positive_ids[:top_k],
                "vector_top3": vec_ids[:top_k],
                "rrf_top3": rrf_ids[:top_k],
                "bm25_hit": _hit_at_k(task.expected_doc_ids, bm25_positive_ids, top_k),
                "vector_hit": _hit_at_k(task.expected_doc_ids, vec_ids, top_k),
                "rrf_hit": _hit_at_k(task.expected_doc_ids, rrf_ids, top_k),
                "bm25_hit1": _hit_at_k(task.expected_doc_ids, bm25_positive_ids, 1),
                "vector_hit1": _hit_at_k(task.expected_doc_ids, vec_ids, 1),
                "rrf_hit1": _hit_at_k(task.expected_doc_ids, rrf_ids, 1),
            }
        )

    def _agg(subset: list[dict[str, Any]], key: str) -> tuple[int, int, float]:
        hits = sum(1 for r in subset if r[key])
        total = len(subset)
        return hits, total, round(hits / total * 100, 1) if total else 0.0

    explicit = [r for r in per_task if r["query_style"] == "explicit"]
    colloquial = [r for r in per_task if r["query_style"] == "colloquial"]
    summary = {}
    for label, key, key1 in [
        ("BM25-only", "bm25_hit", "bm25_hit1"),
        ("Vector-only", "vector_hit", "vector_hit1"),
        ("Hybrid (RRF)", "rrf_hit", "rrf_hit1"),
    ]:
        summary[label] = {
            "overall_at1": _agg(per_task, key1),
            "overall": _agg(per_task, key),
            "explicit": _agg(explicit, key),
            "colloquial": _agg(colloquial, key),
        }
    return {"summary": summary, "per_task": per_task}


def run_mode(
    *,
    mode_name: str,
    use_rag: bool,
    tasks: list[RagBenchmarkTask],
    llm_client: Any,
    retriever: HybridMetricsRetriever | None,
    max_retries: int,
    top_k: int,
) -> list[dict[str, Any]]:
    runner = LocalSubprocessRunner()
    deterministic_llm = _DeterministicLLMProxy(llm_client, temperature=0.0)
    records: list[dict[str, Any]] = []

    print(f"\n=== Running {mode_name} (use_rag={use_rag}, tasks={len(tasks)}) ===", flush=True)
    for idx, task in enumerate(tasks, start=1):
        csv_path = (PROJECT_ROOT / task.csv_rel_path).resolve()
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"rag_eval_{mode_name}_{task.task_id}_") as tmp_dir:
            orch = DataAnalysisOrchestrator(
                llm_client=deterministic_llm,  # type: ignore[arg-type]
                runner=runner,
                max_retries=max_retries,
                ast_guard=ASTSecurityGuard(),
                use_rag=use_rag,
                retriever=retriever,
                rag_top_k=top_k,
            )
            run_result = orch.run(csv_path=csv_path, question=task.question, output_dir=Path(tmp_dir))
            passed, verify_reason = verify_task(task, run_result, run_result.output_files)
        duration_sec = round(time.perf_counter() - start, 2)
        recall_hit = _hit_at_k(task.expected_doc_ids, run_result.retrieved_doc_ids, top_k) if use_rag else None
        status = "PASS" if passed else "FAIL"
        print(
            f"[{mode_name}] [{idx:02d}/{len(tasks)}] {task.task_id} ({task.query_style}) | {status} "
            f"| tokens={run_result.total_tokens} | {duration_sec:.1f}s | docs={run_result.retrieved_doc_ids}",
            flush=True,
        )
        records.append(
            {
                "task_id": task.task_id,
                "query_style": task.query_style,
                "question": task.question,
                "expected_numeric": task.expected_numeric,
                "expected_doc_ids": task.expected_doc_ids,
                "passed": passed,
                "verify_reason": verify_reason,
                "attempts": len(run_result.steps),
                "total_tokens": run_result.total_tokens,
                "duration_sec": duration_sec,
                "retrieved_doc_ids": run_result.retrieved_doc_ids,
                "recall_at_k": recall_hit,
                "final_stdout": run_result.final_stdout.strip()[:400],
            }
        )
    return records


def build_markdown_report(
    off_records: list[dict[str, Any]],
    on_records: list[dict[str, Any]],
    retrieval_ablation: dict[str, Any],
    top_k: int,
) -> str:
    n = len(off_records)
    off_pass = sum(1 for r in off_records if r["passed"])
    on_pass = sum(1 for r in on_records if r["passed"])
    on_recall = sum(1 for r in on_records if r["recall_at_k"])
    off_avg_tok = sum(r["total_tokens"] for r in off_records) / n
    on_avg_tok = sum(r["total_tokens"] for r in on_records) / n
    tok_delta = on_avg_tok - off_avg_tok
    off_avg_lat = sum(r["duration_sec"] for r in off_records) / n
    on_avg_lat = sum(r["duration_sec"] for r in on_records) / n

    lines = [
        "# RAG 业务口径补丁对照评测报告 (RAG Off vs RAG On)",
        "",
        "## 1. 端到端量化对比总表 (12 道口径敏感题)",
        "",
        "| 配置 | 正确题数 | 准确率 (%) | Top-3 召回率 (Recall@3) | 平均单题 Token | 平均单题 Token 增量 | 平均耗时 (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `RAG Off (use_rag=False)` | {off_pass}/{n} | {off_pass/n*100:.1f}% | N/A | {off_avg_tok:.1f} | 0.0 (基线) | {off_avg_lat:.2f} |",
        f"| `RAG On (use_rag=True)` | {on_pass}/{n} | **{on_pass/n*100:.1f}%** (+{(on_pass-off_pass)/n*100:.1f} pp) | **{on_recall/n*100:.1f}%** ({on_recall}/{n}) | {on_avg_tok:.1f} | **+{tok_delta:.1f}** (+{tok_delta/max(off_avg_tok,1)*100:.1f}%) | {on_avg_lat:.2f} |",
        "",
        f"## 2. 检索层消融对比 (Recall@1 & Recall@{top_k}: BM25 vs Vector vs Hybrid RRF)",
        "",
        f"| 检索策略 | 总体 Recall@1 | 总体 Recall@{top_k} | 显式术语题 (Explicit) | 口语/同义词题 (Colloquial) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for label, stats in retrieval_ablation["summary"].items():
        h1, t1, p1 = stats["overall_at1"]
        oh, ot, op = stats["overall"]
        eh, et, ep = stats["explicit"]
        ch, ct, cp = stats["colloquial"]
        lines.append(f"| `{label}` | {p1:.1f}% ({h1}/{t1}) | {op:.1f}% ({oh}/{ot}) | {ep:.1f}% ({eh}/{et}) | {cp:.1f}% ({ch}/{ct}) |")

    lines.extend(["", "## 3. 逐题明细与检索命中情况", "", "| Task ID | Style | Expected Doc | RAG Off | RAG On | RRF Top-3 |", "| :--- | :---: | :--- | :---: | :---: | :--- |"])
    for r_off, r_on in zip(off_records, on_records):
        s_off = "PASS" if r_off["passed"] else "FAIL"
        s_on = "PASS" if r_on["passed"] else "FAIL"
        lines.append(
            f"| `{r_off['task_id']}` | {r_off['query_style']} | `{r_off['expected_doc_ids'][0]}` "
            f"| {s_off} | {s_on} | `{', '.join(r_on['retrieved_doc_ids'])}` |"
        )

    fixed = [(ro, rn) for ro, rn in zip(off_records, on_records) if not ro["passed"] and rn["passed"]]
    lines.extend(["", f"## 4. 典型修复案例（错 → 对，共 {len(fixed)} 例，展示前 4 例）", ""])
    for ro, rn in fixed[:4]:
        lines.extend(
            [
                f"### 案例 `{ro['task_id']}` ({ro['query_style']})",
                f"- **问题**：{ro['question']}",
                f"- **标准真值**：`{ro['expected_numeric']}`（目标口径：`{ro['expected_doc_ids'][0]}`）",
                f"- **RAG Off（失败）**：{ro['verify_reason']}；输出片段：`{ro['final_stdout'].splitlines()[0] if ro['final_stdout'] else '(empty)'}`",
                f"- **RAG On（修复）**：召回 `{rn['retrieved_doc_ids']}`；校验：{rn['verify_reason']}；输出片段：`{rn['final_stdout'].splitlines()[0] if rn['final_stdout'] else '(empty)'}`",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAG Off vs RAG On ablation benchmark.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_RAG_DATASET)
    parser.add_argument("--glossary", type=Path, default=DEFAULT_GLOSSARY_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    tasks = load_rag_tasks(args.dataset)
    retriever = HybridMetricsRetriever(glossary_path=args.glossary)

    print("=== Step 1: Retrieval Layer Ablation (BM25 vs Vector vs Hybrid RRF) ===", flush=True)
    ablation = evaluate_retrieval_ablation(tasks, retriever, top_k=args.top_k)
    for item in ablation["per_task"]:
        print(
            f"  {item['task_id']} ({item['query_style']:10s}) gold={item['expected_doc_ids'][0]:32s} "
            f"| BM25={item['bm25_hit']} Vec={item['vector_hit']} RRF={item['rrf_hit']}",
            flush=True,
        )

    llm_client = LLMClient()
    off_records = run_mode(
        mode_name="rag_off",
        use_rag=False,
        tasks=tasks,
        llm_client=llm_client,
        retriever=None,
        max_retries=args.max_retries,
        top_k=args.top_k,
    )
    on_records = run_mode(
        mode_name="rag_on",
        use_rag=True,
        tasks=tasks,
        llm_client=llm_client,
        retriever=retriever,
        max_retries=args.max_retries,
        top_k=args.top_k,
    )

    report_md = build_markdown_report(off_records, on_records, ablation, args.top_k)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "rag_ablation_results.json"
    md_path = args.output_dir / "rag_ablation_report.md"
    json_path.write_text(
        json.dumps(
            {"retrieval_ablation": ablation, "rag_off": off_records, "rag_on": on_records},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    md_path.write_text(report_md, encoding="utf-8")

    print("\n" + "=" * 72)
    print(report_md)
    print("=" * 72)
    print(f"Saved JSON log : {json_path}")
    print(f"Saved MD report: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

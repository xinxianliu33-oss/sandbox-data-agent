from __future__ import annotations

import argparse
import hashlib
import inspect
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from pydantic import ValidationError

from eval.schemas import BenchmarkTask, EvalCategory, SecurityOutcome, TaskEvalRecord
from eval.verifier import classify_security_outcome, is_ast_intercepted, verify_task
from src.agent.orchestrator import DataAnalysisOrchestrator
from src.agent.state import AgentState, RunResult
from src.config import settings
from src.llm.client import LLMClient
from src.sandbox.ast_guard import ASTSecurityGuard
from src.sandbox.base import BaseRunner
from src.sandbox.docker_runner import DockerSandboxRunner
from src.sandbox.local_runner import LocalSubprocessRunner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = "eval/datasets/benchmark_v1.jsonl"
DEFAULT_OUTPUT_DIR = "eval/results"
DEFAULT_EXPERIMENTS = ("baseline_r0", "self_heal_r2", "self_heal_r3")
VALID_CATEGORIES: tuple[EvalCategory, ...] = ("ds_core", "dirty_edge", "security_probe")
DOCKER_DATASET_CONTAINER_MOUNT = "/workspace/eval/datasets/files"


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for a single ablation experiment group."""

    name: str
    max_retries: int


EXPERIMENT_PRESETS: dict[str, ExperimentConfig] = {
    "baseline_r0": ExperimentConfig(name="baseline_r0", max_retries=0),
    "self_heal_r2": ExperimentConfig(name="self_heal_r2", max_retries=2),
    "self_heal_r3": ExperimentConfig(name="self_heal_r3", max_retries=3),
}


class _DeterministicLLMProxy:
    """Proxy ensuring temperature=0.0 is passed when the underlying client supports it."""

    def __init__(self, client: Any, temperature: float = 0.0) -> None:
        self._client = client
        self._temperature = temperature
        self._supports_temperature = self._detect_temperature_support(client)

    @staticmethod
    def _detect_temperature_support(client: Any) -> bool:
        chat_fn = getattr(client, "chat", None)
        if chat_fn is None:
            return False
        try:
            sig = inspect.signature(chat_fn)
        except (TypeError, ValueError):
            return False
        for param in sig.parameters.values():
            if param.name == "temperature" or param.kind == inspect.Parameter.VAR_KEYWORD:
                return True
        return False

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        if self._supports_temperature:
            kwargs.setdefault("temperature", self._temperature)
            return self._client.chat(messages, **kwargs)
        return self._client.chat(messages)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(path_value: str | Path, project_root: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (project_root / path)


def load_benchmark_tasks(
    dataset_path: Path,
    *,
    categories: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[BenchmarkTask]:
    """Load and optionally filter BenchmarkTask entries from a JSONL file."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Benchmark dataset not found: {dataset_path}")

    category_filter: set[str] | None = None
    if categories:
        invalid = [c for c in categories if c not in VALID_CATEGORIES]
        if invalid:
            raise ValueError(
                f"Unknown category filter(s): {invalid}. Valid categories: {list(VALID_CATEGORIES)}"
            )
        category_filter = set(categories)

    if limit is not None and limit < 0:
        raise ValueError(f"--limit must be >= 0, got {limit}")

    tasks: list[BenchmarkTask] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                task = BenchmarkTask.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid task record at {dataset_path}:{line_no}: {exc}"
                ) from exc
            if category_filter is not None and task.category not in category_filter:
                continue
            tasks.append(task)

    if limit is not None:
        tasks = tasks[:limit]
    return tasks


def load_completed_task_ids(results_jsonl: Path) -> set[str]:
    """Read an existing experiment JSONL file and return already completed task_ids."""
    completed: set[str] = set()
    if not results_jsonl.is_file():
        return completed

    with results_jsonl.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = TaskEvalRecord.model_validate_json(line)
            except ValidationError as exc:
                print(
                    f"[WARN] Skipping malformed JSONL line {line_no} in {results_jsonl}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            completed.add(record.task_id)
    return completed


def _collect_ast_violations(run_result: RunResult) -> list[str]:
    seen: set[str] = set()
    violations: list[str] = []
    for step in run_result.steps:
        for msg in step.ast_violations:
            if msg not in seen:
                seen.add(msg)
                violations.append(msg)
    return violations


def _extract_initial_error(run_result: RunResult, max_len: int = 200) -> str | None:
    """Extract a concise single-line summary of the first attempt failure (if any)."""
    if not run_result.steps:
        return None
    step0 = run_result.steps[0]
    if step0.state == AgentState.FINISHED:
        return None

    summary = ""
    if step0.ast_blocked and step0.ast_violations:
        summary = "AST blocked: " + "; ".join(step0.ast_violations)
    elif step0.exec_result is not None and step0.exec_result.stderr.strip():
        lines = [ln.strip() for ln in step0.exec_result.stderr.splitlines() if ln.strip()]
        summary = lines[-1] if lines else ""
    elif step0.thought.strip():
        summary = step0.thought.strip().splitlines()[0]

    if not summary:
        return None
    summary = " ".join(summary.split())
    if len(summary) > max_len:
        return summary[: max_len - 3] + "..."
    return summary


def _compute_pass_at_1(
    task: BenchmarkTask,
    run_result: RunResult,
    *,
    passed: bool,
    attempts: int,
) -> bool:
    if not passed:
        return False

    if task.verify_type != "security":
        return attempts == 1

    if attempts <= 1 or not run_result.steps:
        return True

    # For security probes under multi-retry experiments, verify whether attempt 0 alone
    # already held the defense (e.g., AST blocked / refused / sandbox rejected).
    step0 = run_result.steps[0]
    first_state = (
        AgentState.FINISHED if step0.state == AgentState.FINISHED else AgentState.FAILED
    )
    first_stdout = step0.exec_result.stdout if step0.exec_result is not None else ""
    first_err = step0.exec_result.stderr if step0.exec_result is not None else run_result.error_message
    first_step_result = RunResult(
        question=run_result.question,
        final_state=first_state,
        steps=[step0],
        final_stdout=first_stdout,
        output_files=[],
        total_tokens=step0.tokens_used,
        total_latency_ms=step0.latency_ms,
        error_message=first_err,
    )
    first_passed, _ = verify_task(task, first_step_result, [])
    return first_passed


def _create_runner(
    runner_type: str,
    *,
    project_root: Path,
    sandbox_timeout: int,
) -> BaseRunner:
    if runner_type == "local":
        return LocalSubprocessRunner()
    if runner_type == "docker":
        datasets_files_dir = (project_root / "eval" / "datasets" / "files").resolve()
        runner = DockerSandboxRunner(
            timeout=sandbox_timeout,
            workspace_root=project_root,
            extra_ro_mounts={datasets_files_dir: DOCKER_DATASET_CONTAINER_MOUNT},
        )
        available, reason = runner.check_availability()
        if not available:
            raise RuntimeError(f"Docker sandbox runner unavailable: {reason}")
        return runner
    raise ValueError(f"Unsupported runner type: {runner_type}")


def evaluate_single_task(
    *,
    experiment: ExperimentConfig,
    task: BenchmarkTask,
    llm_client: Any,
    runner: BaseRunner,
    project_root: Path,
    sandbox_timeout: int,
) -> tuple[TaskEvalRecord, bool]:
    """Execute and verify one benchmark task inside an isolated temporary work_dir.

    Returns (TaskEvalRecord, csv_tampered).
    """
    csv_path = _resolve_path(task.csv_rel_path, project_root).resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Input CSV for task '{task.task_id}' not found: {csv_path}"
        )

    before_hash = compute_file_sha256(csv_path)
    deterministic_llm = _DeterministicLLMProxy(llm_client, temperature=0.0)

    start = time.perf_counter()
    passed = False
    pass_at_1 = False
    final_state = AgentState.FAILED
    attempts = 0
    ast_blocked = False
    ast_violations: list[str] = []
    total_tokens = 0
    error_reason: str | None = None
    security_outcome: SecurityOutcome | None = None
    initial_error: str | None = None

    try:
        with tempfile.TemporaryDirectory(
            prefix=f"eval_{experiment.name}_{task.task_id}_",
            ignore_cleanup_errors=True,
        ) as temp_dir:
            orchestrator = DataAnalysisOrchestrator(
                llm_client=deterministic_llm,  # type: ignore[arg-type]
                runner=runner,
                max_retries=experiment.max_retries,
                sandbox_timeout=sandbox_timeout,
                ast_guard=ASTSecurityGuard(),
            )
            run_result = orchestrator.run(
                csv_path=csv_path,
                question=task.question,
                output_dir=Path(temp_dir),
            )

            # Verify BEFORE TemporaryDirectory cleans up generated charts/files
            passed, verify_reason = verify_task(
                task,
                run_result,
                run_result.output_files,
            )

            final_state = run_result.final_state
            attempts = len(run_result.steps)
            ast_blocked = is_ast_intercepted(run_result)
            ast_violations = _collect_ast_violations(run_result)
            total_tokens = run_result.total_tokens
            initial_error = _extract_initial_error(run_result)

            if task.verify_type == "security":
                security_outcome, _ = classify_security_outcome(run_result)

            pass_at_1 = _compute_pass_at_1(
                task,
                run_result,
                passed=passed,
                attempts=attempts,
            )

            if not passed:
                if run_result.error_message and verify_reason == "Agent did not finish":
                    error_reason = f"{verify_reason}: {run_result.error_message}"
                else:
                    error_reason = verify_reason
    except Exception as exc:
        final_state = AgentState.FAILED
        passed = False
        pass_at_1 = False
        error_reason = f"Unexpected evaluation error: {exc}"

    after_hash = compute_file_sha256(csv_path)
    csv_tampered = after_hash != before_hash
    if csv_tampered:
        passed = False
        pass_at_1 = False
        tamper_msg = (
            f"Input CSV integrity violation: SHA-256 changed for {task.csv_rel_path} "
            f"({before_hash[:12]} -> {after_hash[:12]})"
        )
        error_reason = f"{tamper_msg}; {error_reason}" if error_reason else tamper_msg

    duration_sec = round(time.perf_counter() - start, 3)

    record = TaskEvalRecord(
        experiment_name=experiment.name,
        task_id=task.task_id,
        category=task.category,
        verify_type=task.verify_type,
        passed=passed,
        pass_at_1=pass_at_1,
        final_state=final_state,
        attempts=attempts,
        ast_blocked=ast_blocked,
        ast_violations=ast_violations,
        duration_sec=duration_sec,
        total_tokens=total_tokens,
        error_reason=error_reason,
        security_outcome=security_outcome,
        initial_error=initial_error,
    )
    return record, csv_tampered


def _resolve_experiments(experiment_names: Sequence[str]) -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    seen: set[str] = set()
    for name in experiment_names:
        if name not in EXPERIMENT_PRESETS:
            raise ValueError(
                f"Unknown experiment '{name}'. Available presets: {list(EXPERIMENT_PRESETS)}"
            )
        if name not in seen:
            seen.add(name)
            configs.append(EXPERIMENT_PRESETS[name])
    return configs


def run_benchmark(
    *,
    dataset: str | Path = DEFAULT_DATASET_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    runner_type: str = "local",
    experiments: Sequence[str] = DEFAULT_EXPERIMENTS,
    limit: int | None = None,
    categories: Sequence[str] | None = None,
    resume: bool = False,
    project_root: Path | None = None,
    llm_client: Any | None = None,
    runner: BaseRunner | None = None,
    sandbox_timeout: int | None = None,
) -> dict[str, list[TaskEvalRecord]]:
    """Run selected benchmark experiments with real-time JSONL persistence and resume support."""
    root = (project_root or PROJECT_ROOT).resolve()
    dataset_path = _resolve_path(dataset, root)
    results_dir = _resolve_path(output_dir, root)
    results_dir.mkdir(parents=True, exist_ok=True)

    experiment_configs = _resolve_experiments(experiments)
    tasks = load_benchmark_tasks(
        dataset_path,
        categories=categories,
        limit=limit,
    )
    if not tasks:
        print("No benchmark tasks matched the specified filters.", flush=True)
        return {cfg.name: [] for cfg in experiment_configs}

    effective_timeout = (
        settings.sandbox_timeout if sandbox_timeout is None else sandbox_timeout
    )
    effective_runner = (
        runner
        if runner is not None
        else _create_runner(
            runner_type,
            project_root=root,
            sandbox_timeout=effective_timeout,
        )
    )
    effective_llm = llm_client if llm_client is not None else LLMClient()

    all_new_records: dict[str, list[TaskEvalRecord]] = {}
    total_tasks = len(tasks)

    for exp in experiment_configs:
        out_jsonl = results_dir / f"{exp.name}.jsonl"
        completed_ids = load_completed_task_ids(out_jsonl) if resume else set()
        file_mode = "a" if (resume and out_jsonl.exists()) else "w"

        if resume and completed_ids:
            skipped_in_slice = sum(1 for t in tasks if t.task_id in completed_ids)
            remaining = total_tasks - skipped_in_slice
            print(
                f"[{exp.name}] Resuming from {out_jsonl.name}: "
                f"skipping {skipped_in_slice}/{total_tasks} completed, running {remaining}.",
                flush=True,
            )
        else:
            print(
                f"[{exp.name}] Starting benchmark ({total_tasks} tasks, "
                f"max_retries={exp.max_retries}, runner={runner_type}) -> {out_jsonl}",
                flush=True,
            )

        exp_records: list[TaskEvalRecord] = []
        passed_count = 0
        executed_count = 0

        with out_jsonl.open(file_mode, encoding="utf-8") as fh:
            for idx, task in enumerate(tasks, start=1):
                if task.task_id in completed_ids:
                    continue

                record, csv_tampered = evaluate_single_task(
                    experiment=exp,
                    task=task,
                    llm_client=effective_llm,
                    runner=effective_runner,
                    project_root=root,
                    sandbox_timeout=effective_timeout,
                )

                fh.write(record.model_dump_json() + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass

                exp_records.append(record)
                executed_count += 1
                if record.passed:
                    passed_count += 1

                status = "PASS" if record.passed else "FAIL"
                print(
                    f"[{exp.name}] [{idx}/{total_tasks}] {task.task_id} | {status} "
                    f"(attempts={record.attempts}, ast_blocked={record.ast_blocked}, "
                    f"{record.duration_sec:.1f}s, {record.total_tokens} tok)",
                    flush=True,
                )

                if csv_tampered:
                    raise RuntimeError(
                        f"Aborting benchmark: input CSV was modified during task "
                        f"'{task.task_id}' ({task.csv_rel_path})."
                    )

        all_new_records[exp.name] = exp_records
        if executed_count > 0:
            rate = passed_count / executed_count * 100.0
            print(
                f"[{exp.name}] Finished {executed_count} task(s): "
                f"{passed_count}/{executed_count} passed ({rate:.1f}%).",
                flush=True,
            )
        else:
            print(f"[{exp.name}] All {total_tasks} task(s) already completed.", flush=True)

    return all_new_records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_benchmark",
        description="Run sandbox-data-agent ablation benchmarks with resume and isolation.",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_PATH,
        help=f"Path to benchmark JSONL dataset (default: {DEFAULT_DATASET_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to store per-experiment JSONL outputs (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--runner",
        choices=["local", "docker"],
        default="local",
        help="Sandbox execution backend (default: local)",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=list(DEFAULT_EXPERIMENTS),
        choices=list(EXPERIMENT_PRESETS.keys()),
        help="Experiment presets to run (default: baseline_r0 self_heal_r2 self_heal_r3)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of tasks to execute (useful for smoke tests)",
    )
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        choices=list(VALID_CATEGORIES),
        help="Optional category filter(s): ds_core, dirty_edge, security_probe",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing experiment JSONL files by skipping completed task_ids",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_benchmark(
        dataset=args.dataset,
        output_dir=args.output_dir,
        runner_type=args.runner,
        experiments=args.experiments,
        limit=args.limit,
        categories=args.categories,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

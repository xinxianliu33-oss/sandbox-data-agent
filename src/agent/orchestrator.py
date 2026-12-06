import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger

from src.agent.profiler import profile_csv
from src.agent.prompts import (
    build_initial_user_prompt,
    build_repair_prompt,
    build_system_prompt,
    truncate_stderr,
)
from src.agent.state import AgentState, RunResult, StepRecord
from src.config import settings
from src.llm.client import LLMClient
from src.sandbox.base import BaseRunner, ExecutionResult

_PYTHON_FENCE_RE = re.compile(
    r"```(?:python|py)\s*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_GENERIC_FENCE_RE = re.compile(
    r"```\s*\r?\n(.*?)```",
    re.DOTALL,
)


def extract_python_code(text: str) -> tuple[str, str]:
    """Extract (thought, code) from an LLM response containing a Markdown code block."""
    matches = list(_PYTHON_FENCE_RE.finditer(text))
    if not matches:
        matches = list(_GENERIC_FENCE_RE.finditer(text))
    if not matches:
        return text.strip(), ""

    match = matches[-1]
    code = match.group(1).strip()
    thought = (text[: match.start()] + text[match.end() :]).strip()
    return thought, code


class DataAnalysisOrchestrator:
    def __init__(
        self,
        llm_client: LLMClient,
        runner: BaseRunner,
        max_retries: int | None = None,
        sandbox_timeout: int | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.runner = runner
        self.max_retries = (
            settings.max_retries if max_retries is None else max_retries
        )
        self.sandbox_timeout = (
            settings.sandbox_timeout if sandbox_timeout is None else sandbox_timeout
        )

    def run(
        self,
        csv_path: str | Path,
        question: str,
        output_dir: str | Path,
        on_step: Callable[[StepRecord], None] | None = None,
    ) -> RunResult:
        run_start = time.perf_counter()
        steps: list[StepRecord] = []
        total_tokens = 0

        def _notify(record: StepRecord) -> None:
            if on_step is not None:
                on_step(record)

        work_dir = Path(output_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        charts_dir = work_dir / "outputs"
        charts_dir.mkdir(parents=True, exist_ok=True)

        # 1. PROFILING
        profile_start = time.perf_counter()
        try:
            profile = profile_csv(csv_path)
        except Exception as exc:
            profile_ms = round((time.perf_counter() - profile_start) * 1000, 2)
            failed_step = StepRecord(
                attempt=0,
                state=AgentState.FAILED,
                thought=f"Profiling failed: {exc}",
                latency_ms=profile_ms,
            )
            steps.append(failed_step)
            _notify(failed_step)
            total_latency_ms = round((time.perf_counter() - run_start) * 1000, 2)
            return RunResult(
                question=question,
                final_state=AgentState.FAILED,
                steps=steps,
                total_tokens=0,
                total_latency_ms=total_latency_ms,
                error_message=f"Profiling failed: {exc}",
            )

        profile_ms = round((time.perf_counter() - profile_start) * 1000, 2)
        profiling_record = StepRecord(
            attempt=0,
            state=AgentState.PROFILING,
            thought=(
                f"Profiled {profile.row_count} rows x {profile.col_count} columns "
                f"(encoding={profile.encoding})"
            ),
            latency_ms=profile_ms,
        )
        _notify(profiling_record)

        system_prompt = build_system_prompt(
            csv_path=csv_path,
            output_dir=charts_dir,
            encoding=profile.encoding,
        )
        initial_user_prompt = build_initial_user_prompt(
            question=question,
            profile_markdown=profile.to_prompt_text(),
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": initial_user_prompt},
        ]

        # 2. Self-healing execution loop (attempt 0 .. max_retries)
        for attempt in range(self.max_retries + 1):
            try:
                llm_resp = self.llm_client.chat(messages)
            except Exception as exc:
                logger.error("LLM call failed on attempt {}: {}", attempt, exc)
                failed_step = StepRecord(
                    attempt=attempt,
                    state=AgentState.FAILED,
                    thought=f"LLM call failed: {exc}",
                )
                steps.append(failed_step)
                _notify(failed_step)
                total_latency_ms = round((time.perf_counter() - run_start) * 1000, 2)
                return RunResult(
                    question=question,
                    final_state=AgentState.FAILED,
                    steps=steps,
                    total_tokens=total_tokens,
                    total_latency_ms=total_latency_ms,
                    error_message=f"LLM call failed: {exc}",
                )

            total_tokens += llm_resp.total_tokens
            thought, code = extract_python_code(llm_resp.content)

            _notify(
                StepRecord(
                    attempt=attempt,
                    state=AgentState.CODE_GEN,
                    thought=thought,
                    code=code,
                    tokens_used=llm_resp.total_tokens,
                    latency_ms=llm_resp.latency_ms,
                )
            )

            if not code:
                exec_result = ExecutionResult(
                    success=False,
                    returncode=-1,
                    stdout="",
                    stderr=(
                        "No runnable Python code block found in LLM response. "
                        "Please wrap the full script in ```python ... ``` fences."
                    ),
                    output_files=[],
                    duration_ms=0.0,
                    timed_out=False,
                )
            else:
                exec_result = self.runner.run(
                    code=code,
                    work_dir=work_dir,
                    timeout=self.sandbox_timeout,
                )

            step_latency_ms = round(llm_resp.latency_ms + exec_result.duration_ms, 2)
            _notify(
                StepRecord(
                    attempt=attempt,
                    state=AgentState.SANDBOX_RUN,
                    thought=thought,
                    code=code,
                    exec_result=exec_result,
                    tokens_used=llm_resp.total_tokens,
                    latency_ms=step_latency_ms,
                )
            )

            if exec_result.success:
                finished_step = StepRecord(
                    attempt=attempt,
                    state=AgentState.FINISHED,
                    thought=thought,
                    code=code,
                    exec_result=exec_result,
                    tokens_used=llm_resp.total_tokens,
                    latency_ms=step_latency_ms,
                )
                steps.append(finished_step)
                _notify(finished_step)
                total_latency_ms = round((time.perf_counter() - run_start) * 1000, 2)
                return RunResult(
                    question=question,
                    final_state=AgentState.FINISHED,
                    steps=steps,
                    final_stdout=exec_result.stdout,
                    output_files=exec_result.output_files,
                    total_tokens=total_tokens,
                    total_latency_ms=total_latency_ms,
                    error_message=None,
                )

            if attempt < self.max_retries:
                reflecting_step = StepRecord(
                    attempt=attempt,
                    state=AgentState.REFLECTING,
                    thought=thought,
                    code=code,
                    exec_result=exec_result,
                    tokens_used=llm_resp.total_tokens,
                    latency_ms=step_latency_ms,
                )
                steps.append(reflecting_step)
                _notify(reflecting_step)

                messages.append({"role": "assistant", "content": llm_resp.content})
                repair_prompt = build_repair_prompt(
                    previous_code=code or llm_resp.content,
                    stderr=exec_result.stderr,
                    stdout=exec_result.stdout,
                    timed_out=exec_result.timed_out,
                )
                messages.append({"role": "user", "content": repair_prompt})
            else:
                failed_step = StepRecord(
                    attempt=attempt,
                    state=AgentState.FAILED,
                    thought=thought,
                    code=code,
                    exec_result=exec_result,
                    tokens_used=llm_resp.total_tokens,
                    latency_ms=step_latency_ms,
                )
                steps.append(failed_step)
                _notify(failed_step)
                total_latency_ms = round((time.perf_counter() - run_start) * 1000, 2)
                error_message = (
                    truncate_stderr(exec_result.stderr.strip())
                    or f"Sandbox execution failed with returncode {exec_result.returncode}"
                )
                return RunResult(
                    question=question,
                    final_state=AgentState.FAILED,
                    steps=steps,
                    final_stdout=exec_result.stdout,
                    output_files=exec_result.output_files,
                    total_tokens=total_tokens,
                    total_latency_ms=total_latency_ms,
                    error_message=error_message,
                )

        raise RuntimeError("Unreachable orchestrator loop termination")

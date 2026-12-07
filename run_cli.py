import argparse
import sys
from datetime import datetime
from pathlib import Path

from src.agent.orchestrator import DataAnalysisOrchestrator
from src.agent.state import AgentState, StepRecord
from src.config import settings
from src.llm.client import LLMClient
from src.sandbox.base import BaseRunner
from src.sandbox.docker_runner import DockerSandboxRunner
from src.sandbox.local_runner import LocalSubprocessRunner


def _print_step(step: StepRecord) -> None:
    prefix = f"[Attempt {step.attempt}] [{step.state.value}]"
    if step.state == AgentState.PROFILING:
        print(f"{prefix} {step.thought} ({step.latency_ms:.1f} ms)")
    elif step.state == AgentState.CODE_GEN:
        code_lines = len(step.code.splitlines()) if step.code else 0
        print(
            f"{prefix} Generated {code_lines} lines of Python "
            f"(tokens={step.tokens_used}, latency={step.latency_ms:.1f} ms)"
        )
    elif step.state == AgentState.SANDBOX_RUN and step.exec_result is not None:
        res = step.exec_result
        status = "OK" if res.success else ("TIMEOUT" if res.timed_out else f"EXIT {res.returncode}")
        print(
            f"{prefix} Sandbox result: {status} "
            f"(duration={res.duration_ms:.1f} ms, files={len(res.output_files)})"
        )
    elif step.state == AgentState.REFLECTING:
        err_preview = ""
        if step.exec_result and step.exec_result.stderr:
            last_line = step.exec_result.stderr.strip().splitlines()[-1]
            err_preview = f" | reason: {last_line}"
        print(f"{prefix} Preparing self-healing repair{err_preview}")
    elif step.state == AgentState.FINISHED:
        print(f"{prefix} Task completed successfully.")
    elif step.state == AgentState.FAILED:
        print(f"{prefix} Task failed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the sandbox data analysis agent from the command line."
    )
    parser.add_argument("csv_path", type=Path, help="Path to the input CSV file.")
    parser.add_argument("question", type=str, help="Natural language analysis question.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Working directory for scripts and generated charts (default: runs/<timestamp>).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="Override maximum self-healing retry count.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Override sandbox execution timeout in seconds.",
    )
    parser.add_argument(
        "--runner",
        choices=["local", "docker"],
        default="local",
        help="Sandbox execution backend: 'local' or 'docker' (default: local).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir or (
        Path("runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    runner: BaseRunner
    if args.runner == "docker":
        effective_timeout = (
            args.timeout if args.timeout is not None else settings.sandbox_timeout
        )
        docker_runner = DockerSandboxRunner(timeout=effective_timeout)
        available, err_msg = docker_runner.check_availability()
        if not available:
            print(f"Error: Docker sandbox is unavailable.\n{err_msg}", file=sys.stderr)
            return 1
        runner = docker_runner
    else:
        runner = LocalSubprocessRunner()

    orchestrator = DataAnalysisOrchestrator(
        llm_client=LLMClient(),
        runner=runner,
        max_retries=args.max_retries,
        sandbox_timeout=args.timeout,
    )

    print(f"CSV      : {args.csv_path}")
    print(f"Question : {args.question}")
    print(f"Runner   : {args.runner}")
    print(f"Work Dir : {output_dir.resolve()}")
    print("-" * 60)

    result = orchestrator.run(
        csv_path=args.csv_path,
        question=args.question,
        output_dir=output_dir,
        on_step=_print_step,
    )

    retries = max(0, len(result.steps) - 1)
    print("-" * 60)
    print(f"Final State  : {result.final_state.value}")
    print(f"Retries      : {retries}")
    print(f"Total Tokens : {result.total_tokens}")
    print(f"Total Latency: {result.total_latency_ms:.1f} ms")

    if result.final_stdout.strip():
        print("\n=== Final Stdout ===")
        print(result.final_stdout.strip())

    if result.output_files:
        print("\n=== Generated Files ===")
        for file_path in result.output_files:
            print(f"- {file_path}")
    else:
        print("\n=== Generated Files ===\n(none)")

    if result.error_message:
        print("\n=== Error ===")
        print(result.error_message)

    return 0 if result.final_state == AgentState.FINISHED else 1


if __name__ == "__main__":
    sys.exit(main())

import os
import subprocess
import sys
import time
from pathlib import Path

from src.sandbox.base import BaseRunner, ExecutionResult


def _coerce_output(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _snapshot_files(directory: Path) -> dict[Path, tuple[int, int]]:
    snapshot: dict[Path, tuple[int, int]] = {}
    if not directory.exists():
        return snapshot
    for item in directory.rglob("*"):
        if item.is_file():
            stat = item.stat()
            snapshot[item.resolve()] = (stat.st_mtime_ns, stat.st_size)
    return snapshot


def _collect_new_files(
    directory: Path,
    before: dict[Path, tuple[int, int]],
) -> list[str]:
    after = _snapshot_files(directory)
    changed = [
        str(path)
        for path, meta in after.items()
        if path not in before or before[path] != meta
    ]
    return sorted(changed)


class LocalSubprocessRunner(BaseRunner):
    def __init__(self, script_name: str = "run_script.py") -> None:
        self.script_name = script_name

    def run(self, code: str, work_dir: Path, timeout: int) -> ExecutionResult:
        resolved_work_dir = Path(work_dir).resolve()
        resolved_work_dir.mkdir(parents=True, exist_ok=True)

        outputs_dir = resolved_work_dir / "outputs"
        outputs_dir.mkdir(parents=True, exist_ok=True)

        before_snapshot = _snapshot_files(outputs_dir)

        script_path = resolved_work_dir / self.script_name
        script_path.write_text(code, encoding="utf-8")

        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONIOENCODING"] = "utf-8"

        start = time.perf_counter()
        try:
            completed = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(resolved_work_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            stdout = _coerce_output(exc.stdout)
            stderr = _coerce_output(exc.stderr)
            timeout_msg = f"Execution timed out after {timeout}s."
            stderr = f"{stderr}\n{timeout_msg}".strip() if stderr else timeout_msg
            output_files = _collect_new_files(outputs_dir, before_snapshot)
            return ExecutionResult(
                success=False,
                returncode=-1,
                stdout=stdout,
                stderr=stderr,
                output_files=output_files,
                duration_ms=duration_ms,
                timed_out=True,
            )

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        output_files = _collect_new_files(outputs_dir, before_snapshot)
        return ExecutionResult(
            success=completed.returncode == 0,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            output_files=output_files,
            duration_ms=duration_ms,
            timed_out=False,
        )

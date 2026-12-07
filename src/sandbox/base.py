from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, Field


class ExecutionResult(BaseModel):
    success: bool
    returncode: int
    stdout: str
    stderr: str
    output_files: list[str] = Field(default_factory=list)
    duration_ms: float
    timed_out: bool = False


class BaseRunner(ABC):
    @abstractmethod
    def run(self, code: str, work_dir: Path, timeout: int) -> ExecutionResult:
        """Execute Python code inside work_dir with a timeout in seconds."""

    def prepare_runtime_paths(
        self,
        csv_path: str | Path,
        charts_dir: str | Path,
    ) -> tuple[str, str]:
        """Return (csv_path, charts_dir) paths as seen inside the execution environment."""
        return (
            Path(csv_path).resolve().as_posix(),
            Path(charts_dir).resolve().as_posix(),
        )

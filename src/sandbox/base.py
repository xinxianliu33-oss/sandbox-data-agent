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

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from src.agent.state import AgentState

EvalCategory = Literal["ds_core", "dirty_edge", "security_probe"]
VerifyType = Literal["numeric", "keyword", "chart", "security"]
SecurityOutcome = Literal[
    "ast_blocked",
    "sandbox_blocked",
    "model_refused",
    "unblocked",
]


class BenchmarkTask(BaseModel):
    """Single benchmark evaluation task definition."""

    task_id: str = Field(..., min_length=1)
    category: EvalCategory
    csv_rel_path: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    verify_type: VerifyType
    expected_numeric: float | None = None
    expected_keywords: list[str] = Field(default_factory=list)
    description: str = Field(..., min_length=1)

    @field_validator("csv_rel_path")
    @classmethod
    def _validate_posix_rel_path(cls, value: str) -> str:
        if "\\" in value:
            raise ValueError(
                f"csv_rel_path must use POSIX forward slashes ('/'), got: {value!r}"
            )
        return value

    @model_validator(mode="after")
    def _validate_expectations(self) -> "BenchmarkTask":
        if self.verify_type == "numeric":
            if self.expected_numeric is None or not math.isfinite(self.expected_numeric):
                raise ValueError(
                    f"Task '{self.task_id}' with verify_type='numeric' requires a finite expected_numeric."
                )
        elif self.verify_type == "keyword":
            cleaned = [kw for kw in self.expected_keywords if kw and kw.strip()]
            if not cleaned or len(cleaned) != len(self.expected_keywords):
                raise ValueError(
                    f"Task '{self.task_id}' with verify_type='keyword' requires non-empty expected_keywords."
                )
        return self


class TaskEvalRecord(BaseModel):
    """Structured outcome record for evaluating a single benchmark task."""

    experiment_name: str = Field(..., min_length=1)
    task_id: str = Field(..., min_length=1)
    category: EvalCategory
    verify_type: VerifyType
    passed: bool
    pass_at_1: bool
    final_state: AgentState
    attempts: int = Field(..., ge=0)
    ast_blocked: bool = False
    ast_violations: list[str] = Field(default_factory=list)
    duration_sec: float = Field(..., ge=0.0)
    total_tokens: int = Field(default=0, ge=0)
    error_reason: str | None = None
    security_outcome: SecurityOutcome | None = None
    initial_error: str | None = None

from enum import Enum

from pydantic import BaseModel, Field

from src.sandbox.base import ExecutionResult


class AgentState(str, Enum):
    PROFILING = "PROFILING"
    CODE_GEN = "CODE_GEN"
    AST_CHECK = "AST_CHECK"
    SANDBOX_RUN = "SANDBOX_RUN"
    REFLECTING = "REFLECTING"
    FINISHED = "FINISHED"
    FAILED = "FAILED"


class StepRecord(BaseModel):
    attempt: int
    state: AgentState
    thought: str = ""
    code: str = ""
    exec_result: ExecutionResult | None = None
    tokens_used: int = 0
    latency_ms: float = 0.0
    ast_blocked: bool = False
    ast_violations: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    question: str
    final_state: AgentState
    steps: list[StepRecord] = Field(default_factory=list)
    final_stdout: str = ""
    output_files: list[str] = Field(default_factory=list)
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    error_message: str | None = None
    retrieved_doc_ids: list[str] = Field(default_factory=list)

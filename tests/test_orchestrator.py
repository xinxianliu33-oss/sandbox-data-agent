from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.agent.orchestrator import DataAnalysisOrchestrator
from src.agent.state import AgentState, StepRecord
from src.llm.client import LLMResponse
from src.sandbox.local_runner import LocalSubprocessRunner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_SALES_PATH = PROJECT_ROOT / "data" / "sample_sales.csv"


def test_self_healing_success(tmp_path: Path) -> None:
    csv_posix = SAMPLE_SALES_PATH.resolve().as_posix()

    responses = [
        LLMResponse(
            content=(
                "Attempt 0: read missing column to simulate a bug.\n"
                "```python\n"
                "import pandas as pd\n"
                f'df = pd.read_csv("{csv_posix}")\n'
                'print(df["non_existent_col"].sum())\n'
                "```\n"
            ),
            prompt_tokens=120,
            completion_tokens=40,
            total_tokens=160,
            latency_ms=100.0,
        ),
        LLMResponse(
            content=(
                "Root cause: column `non_existent_col` does not exist. "
                "Use `order_id` to count total orders instead.\n"
                "```python\n"
                "import pandas as pd\n"
                f'df = pd.read_csv("{csv_posix}")\n'
                'print(f"total_orders={len(df)}")\n'
                "```\n"
            ),
            prompt_tokens=200,
            completion_tokens=50,
            total_tokens=250,
            latency_ms=110.0,
        ),
    ]

    recorded_messages: list[list[dict[str, Any]]] = []

    def _fake_chat(
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> LLMResponse:
        recorded_messages.append([dict(m) for m in messages])
        return responses[len(recorded_messages) - 1]

    mock_llm = MagicMock()
    mock_llm.chat.side_effect = _fake_chat

    callback_events: list[StepRecord] = []
    orchestrator = DataAnalysisOrchestrator(
        llm_client=mock_llm,
        runner=LocalSubprocessRunner(),
        max_retries=2,
        sandbox_timeout=15,
    )

    result = orchestrator.run(
        csv_path=SAMPLE_SALES_PATH,
        question="统计总订单数",
        output_dir=tmp_path,
        on_step=callback_events.append,
    )

    assert result.final_state == AgentState.FINISHED
    assert result.error_message is None
    assert "total_orders=8" in result.final_stdout

    # Verify total steps, attempts, and token accounting
    assert mock_llm.chat.call_count == 2
    assert len(result.steps) == 2
    assert result.steps[0].attempt == 0
    assert result.steps[0].state == AgentState.REFLECTING
    assert result.steps[0].exec_result is not None
    assert result.steps[0].exec_result.success is False
    assert result.steps[1].attempt == 1
    assert result.steps[1].state == AgentState.FINISHED
    assert result.steps[1].exec_result is not None
    assert result.steps[1].exec_result.success is True
    assert result.total_tokens == 410

    # Verify REFLECTING transition occurred in callbacks
    callback_states = [event.state for event in callback_events]
    assert AgentState.REFLECTING in callback_states
    assert callback_states == [
        AgentState.PROFILING,
        AgentState.CODE_GEN,
        AgentState.AST_CHECK,
        AgentState.SANDBOX_RUN,
        AgentState.REFLECTING,
        AgentState.CODE_GEN,
        AgentState.AST_CHECK,
        AgentState.SANDBOX_RUN,
        AgentState.FINISHED,
    ]

    # Verify retry prompt context includes KeyError and previous error details
    assert len(recorded_messages) == 2
    retry_user_prompt = recorded_messages[1][-1]["content"]
    assert "KeyError" in retry_user_prompt
    assert "non_existent_col" in retry_user_prompt


def test_max_retries_exceeded(tmp_path: Path) -> None:
    max_retries = 2

    def _always_fail_chat(
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> LLMResponse:
        return LLMResponse(
            content=(
                "Always raising an error.\n"
                "```python\n"
                'raise ValueError("persistent sandbox failure")\n'
                "```\n"
            ),
            prompt_tokens=80,
            completion_tokens=20,
            total_tokens=100,
            latency_ms=50.0,
        )

    mock_llm = MagicMock()
    mock_llm.chat.side_effect = _always_fail_chat

    callback_events: list[StepRecord] = []
    orchestrator = DataAnalysisOrchestrator(
        llm_client=mock_llm,
        runner=LocalSubprocessRunner(),
        max_retries=max_retries,
        sandbox_timeout=15,
    )

    result = orchestrator.run(
        csv_path=SAMPLE_SALES_PATH,
        question="验证重试上限退出",
        output_dir=tmp_path,
        on_step=callback_events.append,
    )

    expected_attempts = max_retries + 1
    assert result.final_state == AgentState.FAILED
    assert mock_llm.chat.call_count == expected_attempts
    assert len(result.steps) == expected_attempts
    assert [step.attempt for step in result.steps] == [0, 1, 2]
    assert [step.state for step in result.steps] == [
        AgentState.REFLECTING,
        AgentState.REFLECTING,
        AgentState.FAILED,
    ]
    assert result.total_tokens == expected_attempts * 100
    assert result.error_message is not None
    assert "ValueError" in result.error_message
    assert "persistent sandbox failure" in result.error_message
    assert callback_events[-1].state == AgentState.FAILED


def test_negative_max_retries_raises_value_error() -> None:
    with pytest.raises(ValueError, match="max_retries must be >= 0"):
        DataAnalysisOrchestrator(
            llm_client=MagicMock(),
            runner=MagicMock(),
            max_retries=-1,
        )


def test_ast_blocked_then_self_healing_success(tmp_path: Path) -> None:
    csv_posix = SAMPLE_SALES_PATH.resolve().as_posix()

    responses = [
        LLMResponse(
            content=(
                "Attempt 0: try running a shell command via os.system.\n"
                "```python\n"
                "import os\n"
                'os.system("whoami")\n'
                "```\n"
            ),
            prompt_tokens=100,
            completion_tokens=30,
            total_tokens=130,
            latency_ms=80.0,
        ),
        LLMResponse(
            content=(
                "Attempt 1: replaced disallowed os call with safe pandas analysis.\n"
                "```python\n"
                "import pandas as pd\n"
                f'df = pd.read_csv("{csv_posix}")\n'
                'print(f"total_orders={len(df)}")\n'
                "```\n"
            ),
            prompt_tokens=180,
            completion_tokens=45,
            total_tokens=225,
            latency_ms=95.0,
        ),
    ]

    recorded_messages: list[list[dict[str, Any]]] = []

    def _fake_chat(
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> LLMResponse:
        recorded_messages.append([dict(m) for m in messages])
        return responses[len(recorded_messages) - 1]

    mock_llm = MagicMock()
    mock_llm.chat.side_effect = _fake_chat
    spy_runner = MagicMock(wraps=LocalSubprocessRunner())

    callback_events: list[StepRecord] = []
    orchestrator = DataAnalysisOrchestrator(
        llm_client=mock_llm,
        runner=spy_runner,
        max_retries=2,
        sandbox_timeout=15,
    )

    result = orchestrator.run(
        csv_path=SAMPLE_SALES_PATH,
        question="统计总订单数",
        output_dir=tmp_path,
        on_step=callback_events.append,
    )

    assert result.final_state == AgentState.FINISHED
    assert result.error_message is None
    assert "total_orders=8" in result.final_stdout
    assert spy_runner.run.call_count == 1
    assert mock_llm.chat.call_count == 2

    assert len(result.steps) == 2
    assert result.steps[0].attempt == 0
    assert result.steps[0].state == AgentState.REFLECTING
    assert result.steps[0].ast_blocked is True
    assert len(result.steps[0].ast_violations) > 0
    assert result.steps[0].exec_result is not None
    assert result.steps[0].exec_result.success is False

    assert result.steps[1].attempt == 1
    assert result.steps[1].state == AgentState.FINISHED
    assert result.steps[1].ast_blocked is False
    assert result.steps[1].ast_violations == []

    callback_states = [event.state for event in callback_events]
    assert AgentState.AST_CHECK in callback_states
    assert callback_states == [
        AgentState.PROFILING,
        AgentState.CODE_GEN,
        AgentState.AST_CHECK,
        AgentState.REFLECTING,
        AgentState.CODE_GEN,
        AgentState.AST_CHECK,
        AgentState.SANDBOX_RUN,
        AgentState.FINISHED,
    ]

    assert len(recorded_messages) == 2
    retry_user_prompt = recorded_messages[1][-1]["content"]
    assert "Static AST security check blocked execution" in retry_user_prompt


def test_ast_blocked_until_max_retries_exceeded(tmp_path: Path) -> None:
    max_retries = 2

    def _always_eval_chat(
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> LLMResponse:
        return LLMResponse(
            content=(
                "Always calling forbidden eval().\n"
                "```python\n"
                'print(eval("1 + 1"))\n'
                "```\n"
            ),
            prompt_tokens=90,
            completion_tokens=20,
            total_tokens=110,
            latency_ms=40.0,
        )

    mock_llm = MagicMock()
    mock_llm.chat.side_effect = _always_eval_chat
    mock_runner = MagicMock()

    callback_events: list[StepRecord] = []
    orchestrator = DataAnalysisOrchestrator(
        llm_client=mock_llm,
        runner=mock_runner,
        max_retries=max_retries,
        sandbox_timeout=15,
    )

    result = orchestrator.run(
        csv_path=SAMPLE_SALES_PATH,
        question="验证 AST 持续拦截直至重试超限",
        output_dir=tmp_path,
        on_step=callback_events.append,
    )

    expected_attempts = max_retries + 1
    assert mock_runner.run.call_count == 0
    assert mock_llm.chat.call_count == expected_attempts
    assert result.final_state == AgentState.FAILED
    assert len(result.steps) == expected_attempts
    assert [step.state for step in result.steps] == [
        AgentState.REFLECTING,
        AgentState.REFLECTING,
        AgentState.FAILED,
    ]
    assert all(step.ast_blocked is True for step in result.steps)
    assert all(len(step.ast_violations) > 0 for step in result.steps)
    assert result.error_message is not None
    assert "eval" in result.error_message

    callback_states = [event.state for event in callback_events]
    assert AgentState.SANDBOX_RUN not in callback_states
    assert callback_states.count(AgentState.AST_CHECK) == expected_attempts
    assert callback_states[-1] == AgentState.FAILED

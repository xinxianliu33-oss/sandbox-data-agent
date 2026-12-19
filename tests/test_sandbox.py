from __future__ import annotations

import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import docker
import pytest
from docker.errors import DockerException, ImageNotFound
from requests.exceptions import ReadTimeout

from src.sandbox.docker_runner import DockerSandboxRunner, OOM_ERROR_PREFIX

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = "sandbox-data-agent:latest"


def _check_docker_sandbox(image_name: str = DEFAULT_IMAGE) -> tuple[bool, str]:
    try:
        client = docker.from_env()
        client.ping()
        client.images.get(image_name)
    except DockerException as exc:
        return False, f"Docker daemon or image '{image_name}' unavailable: {exc}"
    except Exception as exc:
        return False, f"Docker check failed: {exc}"
    return True, ""


_DOCKER_AVAILABLE, _DOCKER_SKIP_REASON = _check_docker_sandbox()


def _build_mock_client(
    wait_return: Any = None,
    wait_side_effect: Exception | None = None,
    stdout_bytes: bytes = b"ok\n",
    stderr_bytes: bytes = b"",
    oom_killed: bool = False,
) -> tuple[MagicMock, MagicMock]:
    container = MagicMock()
    if wait_side_effect is not None:
        container.wait.side_effect = wait_side_effect
    else:
        container.wait.return_value = (
            {"StatusCode": 0} if wait_return is None else wait_return
        )
    container.attrs = {"State": {"OOMKilled": oom_killed}}

    def _logs(*, stdout: bool = True, stderr: bool = True) -> bytes:
        if stdout and not stderr:
            return stdout_bytes
        if stderr and not stdout:
            return stderr_bytes
        return stdout_bytes + stderr_bytes

    container.logs.side_effect = _logs

    client = MagicMock()
    client.images.get.return_value = MagicMock()
    client.containers.run.return_value = container
    return client, container


# ---------------------------------------------------------------------------
# Mock Unit Tests (always run without requiring a local Docker daemon)
# ---------------------------------------------------------------------------


def test_docker_runner_passes_security_kwargs_and_mounts(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    data_dir = workspace / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "sample.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    outputs_dir = tmp_path / "outputs"
    runs_dir = tmp_path / "runs"

    client, container = _build_mock_client(stdout_bytes=b"hello sandbox\n")

    def _fake_run(**kwargs: Any) -> MagicMock:
        # Simulate script writing a chart into the mounted outputs directory
        (outputs_dir / "chart.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
        return container

    client.containers.run.side_effect = _fake_run

    runner = DockerSandboxRunner(
        image_name=DEFAULT_IMAGE,
        timeout=25,
        mem_limit="256m",
        memswap_limit="256m",
        nano_cpus=500_000_000,
        pids_limit=32,
        network_mode="none",
        workspace_root=workspace,
        output_dir=outputs_dir,
        runs_dir=runs_dir,
        client=client,
    )

    result = runner.run("print('hello sandbox')")

    assert result.success is True
    assert result.returncode == 0
    assert result.timed_out is False
    assert result.stdout == "hello sandbox\n"
    assert result.stderr == ""
    assert result.duration_ms >= 0
    assert len(result.output_files) == 1
    assert Path(result.output_files[0]).name == "chart.png"

    client.images.get.assert_called_once_with(DEFAULT_IMAGE)
    client.containers.run.assert_called_once()
    kwargs = client.containers.run.call_args.kwargs

    assert kwargs["image"] == DEFAULT_IMAGE
    assert kwargs["command"] == ["python", "/workspace/run_script.py"]
    assert kwargs["working_dir"] == "/workspace"
    assert kwargs["network_mode"] == "none"
    assert kwargs["read_only"] is True
    assert kwargs["mem_limit"] == "256m"
    assert kwargs["memswap_limit"] == "256m"
    assert kwargs["nano_cpus"] == 500_000_000
    assert kwargs["pids_limit"] == 32
    assert kwargs["cap_drop"] == ["ALL"]
    assert kwargs["security_opt"] == ["no-new-privileges:true"]
    assert kwargs["tmpfs"] == {"/tmp": "size=64m,mode=1777"}
    assert kwargs["detach"] is True
    assert kwargs["auto_remove"] is False

    volumes = kwargs["volumes"]
    assert volumes[str(data_dir.resolve())] == {
        "bind": "/workspace/data",
        "mode": "ro",
    }
    assert volumes[str(outputs_dir.resolve())] == {
        "bind": "/workspace/outputs",
        "mode": "rw",
    }
    script_mounts = [
        (host, cfg)
        for host, cfg in volumes.items()
        if cfg["bind"] == "/workspace/run_script.py"
    ]
    assert len(script_mounts) == 1
    assert script_mounts[0][1]["mode"] == "ro"
    assert Path(script_mounts[0][0]).is_absolute()
    assert Path(script_mounts[0][0]).exists()

    container.wait.assert_called_once_with(timeout=25)
    container.remove.assert_called_once_with(force=True)


def test_docker_runner_timeout_kills_and_removes_container(tmp_path: Path) -> None:
    client, container = _build_mock_client(
        wait_side_effect=ReadTimeout("Read timed out."),
        stdout_bytes=b"partial output",
        stderr_bytes=b"",
    )

    runner = DockerSandboxRunner(
        workspace_root=tmp_path,
        output_dir=tmp_path / "outputs",
        runs_dir=tmp_path / "runs",
        client=client,
    )

    result = runner.run("while True: pass", timeout=2)

    assert result.success is False
    assert result.timed_out is True
    assert result.returncode == -1
    assert "timed out" in result.stderr.lower()
    assert "2s" in result.stderr
    assert result.stdout == "partial output"

    container.wait.assert_called_once_with(timeout=2)
    container.kill.assert_called_once()
    container.remove.assert_called_once_with(force=True)


@pytest.mark.parametrize(
    ("status_code", "oom_killed"),
    [
        (137, True),
        (1, True),
        (137, False),
    ],
)
def test_docker_runner_oom_detection(
    tmp_path: Path,
    status_code: int,
    oom_killed: bool,
) -> None:
    client, container = _build_mock_client(
        wait_return={"StatusCode": status_code},
        stderr_bytes=b"Killed\n",
        oom_killed=oom_killed,
    )

    runner = DockerSandboxRunner(
        workspace_root=tmp_path,
        output_dir=tmp_path / "outputs",
        runs_dir=tmp_path / "runs",
        client=client,
    )

    result = runner.run("a = [0] * (10**9)")

    assert result.success is False
    assert result.timed_out is False
    assert result.stderr.startswith(OOM_ERROR_PREFIX)
    assert "Killed" in result.stderr
    container.reload.assert_called_once()
    container.remove.assert_called_once_with(force=True)


def test_docker_runner_image_not_found_raises_build_guidance(tmp_path: Path) -> None:
    client = MagicMock()
    client.images.get.side_effect = ImageNotFound("No such image")

    runner = DockerSandboxRunner(
        image_name=DEFAULT_IMAGE,
        workspace_root=tmp_path,
        output_dir=tmp_path / "outputs",
        runs_dir=tmp_path / "runs",
        client=client,
    )

    with pytest.raises(RuntimeError) as exc_info:
        runner.run("print(1)")

    message = str(exc_info.value)
    assert (
        "docker build -t sandbox-data-agent:latest -f docker/Dockerfile.sandbox docker/"
        in message
    )


def test_docker_runner_daemon_unavailable_raises_clear_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_from_env() -> Any:
        raise DockerException("Error while fetching server API version")

    monkeypatch.setattr("src.sandbox.docker_runner.docker.from_env", _fail_from_env)

    runner = DockerSandboxRunner(
        workspace_root=tmp_path,
        output_dir=tmp_path / "outputs",
        runs_dir=tmp_path / "runs",
    )

    with pytest.raises(RuntimeError, match="Docker Desktop|Docker daemon"):
        runner.run("print(1)")


def test_docker_runner_prepare_runtime_paths_for_internal_and_external_csv(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    data_dir = workspace / "data"
    data_dir.mkdir(parents=True)
    internal_csv = data_dir / "sample_sales.csv"
    internal_csv.write_text("a\n1\n", encoding="utf-8")

    external_csv = tmp_path / "uploaded.csv"
    external_csv.write_text("a\n2\n", encoding="utf-8")

    client, _ = _build_mock_client()
    runner = DockerSandboxRunner(workspace_root=workspace, client=client)

    csv_in_container, out_in_container = runner.prepare_runtime_paths(
        internal_csv, tmp_path / "outputs"
    )
    assert csv_in_container == "/workspace/data/sample_sales.csv"
    assert out_in_container == "/workspace/outputs"

    ext_in_container, out_in_container2 = runner.prepare_runtime_paths(
        external_csv, tmp_path / "outputs"
    )
    assert ext_in_container == "/workspace/input/uploaded.csv"
    assert out_in_container2 == "/workspace/outputs"

    runner.run("print('ok')", work_dir=tmp_path / "work")
    volumes = client.containers.run.call_args.kwargs["volumes"]
    assert volumes[str(external_csv.resolve())] == {
        "bind": "/workspace/input/uploaded.csv",
        "mode": "ro",
    }


def test_docker_runner_extra_ro_mounts_maps_dataset_dir_readonly(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    dataset_files = workspace / "eval" / "datasets" / "files"
    dataset_files.mkdir(parents=True)
    eval_csv = dataset_files / "sales_core.csv"
    eval_csv.write_text("a,b\n1,2\n", encoding="utf-8")

    client, _ = _build_mock_client()
    runner = DockerSandboxRunner(
        workspace_root=workspace,
        client=client,
        extra_ro_mounts={dataset_files: "/workspace/eval/datasets/files/"},
    )

    csv_in_container, out_in_container = runner.prepare_runtime_paths(
        eval_csv, tmp_path / "outputs"
    )
    assert csv_in_container == "/workspace/eval/datasets/files/sales_core.csv"
    assert out_in_container == "/workspace/outputs"

    runner.run("print('ok')", work_dir=tmp_path / "work")
    volumes = client.containers.run.call_args.kwargs["volumes"]
    assert volumes[str(dataset_files.resolve())] == {
        "bind": "/workspace/eval/datasets/files",
        "mode": "ro",
    }
    # Should NOT create redundant single-file /workspace/input mount
    assert all(
        cfg["bind"] != "/workspace/input/sales_core.csv" for cfg in volumes.values()
    )


# ---------------------------------------------------------------------------
# Real Docker Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(not _DOCKER_AVAILABLE, reason=_DOCKER_SKIP_REASON)
def test_integration_compute_and_save_chart(tmp_path: Path) -> None:
    outputs_dir = tmp_path / "outputs"
    runs_dir = tmp_path / "runs"

    runner = DockerSandboxRunner(
        image_name=DEFAULT_IMAGE,
        timeout=30,
        workspace_root=PROJECT_ROOT,
        output_dir=outputs_dir,
        runs_dir=runs_dir,
    )

    code = """
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("/workspace/data/sample_sales.csv")
mean_units = df["units_sold"].dropna().mean()
print(f"mean_units={mean_units:.2f}")

plt.figure(figsize=(6, 4))
df["units_sold"].fillna(0).plot(kind="bar")
plt.title("Units Sold")
plt.savefig("/workspace/outputs/sample_chart.png", dpi=100, bbox_inches="tight")
plt.close()
"""

    result = runner.run(code)

    assert result.success is True, f"stderr={result.stderr}"
    assert result.returncode == 0
    assert result.timed_out is False
    assert "mean_units=" in result.stdout

    expected_chart = (outputs_dir / "sample_chart.png").resolve()
    assert expected_chart.exists()
    assert expected_chart.stat().st_size > 0
    assert str(expected_chart) in result.output_files


@pytest.mark.integration
@pytest.mark.skipif(not _DOCKER_AVAILABLE, reason=_DOCKER_SKIP_REASON)
def test_integration_network_isolation(tmp_path: Path) -> None:
    runner = DockerSandboxRunner(
        image_name=DEFAULT_IMAGE,
        timeout=15,
        workspace_root=PROJECT_ROOT,
        output_dir=tmp_path / "outputs",
        runs_dir=tmp_path / "runs",
    )

    code = """
import socket
socket.create_connection(("8.8.8.8", 53), timeout=2)
print("NETWORK_REACHABLE")
"""

    result = runner.run(code)

    assert result.success is False
    assert result.returncode != 0
    assert "NETWORK_REACHABLE" not in result.stdout


@pytest.mark.integration
@pytest.mark.skipif(not _DOCKER_AVAILABLE, reason=_DOCKER_SKIP_REASON)
def test_integration_readonly_data_mount(tmp_path: Path) -> None:
    runner = DockerSandboxRunner(
        image_name=DEFAULT_IMAGE,
        timeout=15,
        workspace_root=PROJECT_ROOT,
        output_dir=tmp_path / "outputs",
        runs_dir=tmp_path / "runs",
    )

    code = """
with open("/workspace/data/sample_sales.csv", "w", encoding="utf-8") as f:
    f.write("corrupted")
"""

    result = runner.run(code)

    assert result.success is False
    assert result.returncode != 0
    assert any(
        keyword in result.stderr
        for keyword in ("OSError", "PermissionError", "Read-only file system")
    )


@pytest.mark.integration
@pytest.mark.skipif(not _DOCKER_AVAILABLE, reason=_DOCKER_SKIP_REASON)
def test_integration_infinite_loop_timeout_and_zero_container_leak(
    tmp_path: Path,
) -> None:
    client = docker.from_env()
    before_ids = {c.id for c in client.containers.list(all=True)}

    runner = DockerSandboxRunner(
        image_name=DEFAULT_IMAGE,
        timeout=2,
        workspace_root=PROJECT_ROOT,
        output_dir=tmp_path / "outputs",
        runs_dir=tmp_path / "runs",
        client=client,
    )

    start = time.perf_counter()
    result = runner.run("while True:\n    pass\n", timeout=2)
    elapsed = time.perf_counter() - start

    assert result.success is False
    assert result.timed_out is True
    assert "timed out" in result.stderr.lower()
    assert elapsed < 10.0, f"Expected timeout termination near 2s, took {elapsed:.2f}s"

    after_ids = {c.id for c in client.containers.list(all=True)}
    leaked_ids = after_ids - before_ids
    assert leaked_ids == set(), f"Leaked containers found: {leaked_ids}"

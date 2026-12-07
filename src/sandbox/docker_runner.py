from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import docker
from docker import DockerClient
from docker.errors import APIError, DockerException, ImageNotFound, NotFound
from requests.exceptions import (
    ConnectionError as RequestsConnectionError,
    Timeout as RequestsTimeout,
)

from src.sandbox.base import BaseRunner, ExecutionResult
from src.sandbox.local_runner import (
    _coerce_output,
    _collect_new_files,
    _snapshot_files,
)

OOM_ERROR_PREFIX = (
    "[Sandbox OOM Error] Container exceeded memory limit and was killed."
)


class DockerSandboxRunner(BaseRunner):
    """Isolated Docker-based Python code execution runner."""

    def __init__(
        self,
        image_name: str = "sandbox-data-agent:latest",
        timeout: int = 30,
        mem_limit: str = "512m",
        memswap_limit: str = "512m",
        nano_cpus: int = 1_000_000_000,
        pids_limit: int = 64,
        network_mode: str = "none",
        workspace_root: str | Path = ".",
        output_dir: str | Path = "outputs",
        runs_dir: str | Path = "runs",
        client: DockerClient | None = None,
        script_name: str = "run_script.py",
        extra_ro_mounts: dict[str | Path, str] | None = None,
    ) -> None:
        self.image_name = image_name
        self.timeout = timeout
        self.mem_limit = mem_limit
        self.memswap_limit = memswap_limit
        self.nano_cpus = nano_cpus
        self.pids_limit = pids_limit
        self.network_mode = network_mode
        self.workspace_root = Path(workspace_root)
        self.output_dir = Path(output_dir)
        self.runs_dir = Path(runs_dir)
        self._client = client
        self.script_name = script_name
        self.extra_ro_mounts: dict[Path, str] = {}
        if extra_ro_mounts:
            for host_path, container_path in extra_ro_mounts.items():
                normalized_target = "/" + container_path.strip("/")
                self.extra_ro_mounts[Path(host_path).resolve()] = normalized_target
        self._extra_input_mounts: dict[str, dict[str, str]] = {}

    def _get_client(self) -> DockerClient:
        if self._client is not None:
            return self._client
        try:
            self._client = docker.from_env()
        except DockerException as exc:
            raise RuntimeError(
                "Unable to connect to Docker daemon. Please ensure Docker Desktop "
                f"or the Docker service is running. Details: {exc}"
            ) from exc
        return self._client

    def _ensure_image(self, client: DockerClient) -> None:
        try:
            client.images.get(self.image_name)
        except ImageNotFound as exc:
            raise RuntimeError(
                f"Docker sandbox image '{self.image_name}' not found. "
                "Please build it first using:\n"
                f"  docker build -t {self.image_name} -f docker/Dockerfile.sandbox docker/"
            ) from exc
        except DockerException as exc:
            raise RuntimeError(
                "Docker daemon is unavailable while checking sandbox image "
                f"'{self.image_name}'. Please verify Docker Desktop is running. "
                f"Details: {exc}"
            ) from exc

    def check_availability(self) -> tuple[bool, str]:
        """Verify Docker daemon connectivity and sandbox image presence."""
        try:
            client = self._get_client()
            if hasattr(client, "ping"):
                client.ping()
            self._ensure_image(client)
        except (RuntimeError, DockerException) as exc:
            return False, str(exc)
        return True, ""

    def prepare_runtime_paths(
        self,
        csv_path: str | Path,
        charts_dir: str | Path,
    ) -> tuple[str, str]:
        """Map host CSV and output paths to container-internal /workspace paths."""
        _ = charts_dir
        self._extra_input_mounts = {}
        resolved_csv = Path(csv_path).resolve()
        data_dir = (self.workspace_root / "data").resolve()

        try:
            rel_path = resolved_csv.relative_to(data_dir)
            container_csv = f"/workspace/data/{rel_path.as_posix()}"
            return container_csv, "/workspace/outputs"
        except ValueError:
            pass

        for host_mount_path, container_mount_path in self.extra_ro_mounts.items():
            try:
                rel_path = resolved_csv.relative_to(host_mount_path)
            except ValueError:
                continue
            if rel_path == Path("."):
                container_csv = container_mount_path
            else:
                container_csv = f"{container_mount_path}/{rel_path.as_posix()}"
            return container_csv, "/workspace/outputs"

        container_csv = f"/workspace/input/{resolved_csv.name}"
        self._extra_input_mounts[str(resolved_csv)] = {
            "bind": container_csv,
            "mode": "ro",
        }
        return container_csv, "/workspace/outputs"

    def _prepare_paths(self, work_dir: Path | str | None) -> tuple[Path, Path]:
        if work_dir is not None:
            script_dir = Path(work_dir).resolve()
            script_dir.mkdir(parents=True, exist_ok=True)
            effective_output_dir = (script_dir / "outputs").resolve()
        else:
            run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
            script_dir = (self.runs_dir / run_id).resolve()
            script_dir.mkdir(parents=True, exist_ok=True)
            effective_output_dir = self.output_dir.resolve()

        effective_output_dir.mkdir(parents=True, exist_ok=True)
        return script_dir, effective_output_dir

    def _build_volumes(
        self,
        script_path: Path,
        effective_output_dir: Path,
    ) -> dict[str, dict[str, str]]:
        volumes: dict[str, dict[str, str]] = {
            str(script_path.resolve()): {
                "bind": "/workspace/run_script.py",
                "mode": "ro",
            },
            str(effective_output_dir.resolve()): {
                "bind": "/workspace/outputs",
                "mode": "rw",
            },
        }

        data_dir = (self.workspace_root / "data").resolve()
        if data_dir.exists() and data_dir.is_dir():
            volumes[str(data_dir)] = {
                "bind": "/workspace/data",
                "mode": "ro",
            }

        for host_mount_path, container_mount_path in self.extra_ro_mounts.items():
            if host_mount_path.exists():
                volumes[str(host_mount_path)] = {
                    "bind": container_mount_path,
                    "mode": "ro",
                }

        for host_path, mount_cfg in self._extra_input_mounts.items():
            if Path(host_path).exists():
                volumes[host_path] = mount_cfg

        return volumes

    def run(
        self,
        code: str,
        work_dir: Path | str | None = None,
        timeout: int | None = None,
    ) -> ExecutionResult:
        effective_timeout = self.timeout if timeout is None else timeout

        client = self._get_client()
        self._ensure_image(client)

        script_dir, effective_output_dir = self._prepare_paths(work_dir)
        before_snapshot = _snapshot_files(effective_output_dir)

        script_path = script_dir / self.script_name
        script_path.write_text(code, encoding="utf-8")

        volumes = self._build_volumes(script_path, effective_output_dir)

        start = time.perf_counter()
        container: Any = None
        timed_out = False
        oom_killed = False
        returncode = -1
        stdout = ""
        stderr = ""

        try:
            try:
                container = client.containers.run(
                    image=self.image_name,
                    command=["python", "/workspace/run_script.py"],
                    working_dir="/workspace",
                    volumes=volumes,
                    network_mode=self.network_mode,
                    mem_limit=self.mem_limit,
                    memswap_limit=self.memswap_limit,
                    nano_cpus=self.nano_cpus,
                    pids_limit=self.pids_limit,
                    read_only=True,
                    tmpfs={"/tmp": "size=64m,mode=1777"},
                    cap_drop=["ALL"],
                    security_opt=["no-new-privileges:true"],
                    detach=True,
                    auto_remove=False,
                )
            except DockerException as exc:
                raise RuntimeError(
                    "Failed to launch Docker sandbox container. Please ensure Docker "
                    f"Desktop is running and configured properly. Details: {exc}"
                ) from exc

            try:
                wait_result = container.wait(timeout=effective_timeout)
                if isinstance(wait_result, dict):
                    returncode = int(wait_result.get("StatusCode", -1))
                else:
                    returncode = int(wait_result)
            except (RequestsTimeout, RequestsConnectionError, TimeoutError):
                timed_out = True
                returncode = -1
                try:
                    container.kill()
                except DockerException:
                    pass
            except APIError as exc:
                err_lower = str(exc).lower()
                if "timed out" in err_lower or "timeout" in err_lower:
                    timed_out = True
                    returncode = -1
                    try:
                        container.kill()
                    except DockerException:
                        pass
                else:
                    raise

            try:
                container.reload()
            except DockerException:
                pass

            attrs = getattr(container, "attrs", None)
            state = attrs.get("State", {}) if isinstance(attrs, dict) else {}
            oom_killed = bool(state.get("OOMKilled", False))

            try:
                stdout = _coerce_output(container.logs(stdout=True, stderr=False))
                stderr = _coerce_output(container.logs(stdout=False, stderr=True))
            except DockerException:
                pass

            if timed_out:
                timeout_msg = f"Execution timed out after {effective_timeout}s."
                stderr = f"{stderr}\n{timeout_msg}".strip() if stderr else timeout_msg
            elif oom_killed or returncode == 137:
                stderr = (
                    f"{OOM_ERROR_PREFIX}\n{stderr}".strip()
                    if stderr
                    else OOM_ERROR_PREFIX
                )
        finally:
            if container is not None:
                try:
                    container.remove(force=True)
                except NotFound:
                    pass
                except DockerException:
                    pass

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        output_files = _collect_new_files(effective_output_dir, before_snapshot)
        success = (not timed_out) and (not oom_killed) and (returncode == 0)

        return ExecutionResult(
            success=success,
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            output_files=output_files,
            duration_ms=duration_ms,
            timed_out=timed_out,
        )

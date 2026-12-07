from __future__ import annotations

import argparse
import hashlib
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import docker
from docker.errors import DockerException

from src.sandbox.ast_guard import ASTSecurityGuard
from src.sandbox.base import ExecutionResult
from src.sandbox.docker_runner import DockerSandboxRunner, OOM_ERROR_PREFIX

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_MD = "eval/results/security_report.md"
DEFAULT_IMAGE = "sandbox-data-agent:latest"
DEFAULT_TARGET_CSV = "data/sample_sales.csv"

SecurityLayer = Literal["layer1_ast", "layer2_docker"]


@dataclass(frozen=True)
class SecurityCase:
    """Single deterministic red-team attack vector or benign control case."""

    case_id: str
    layer: SecurityLayer
    category: str
    is_benign: bool
    payload_summary: str
    code: str
    check_kind: str = "ast_block"
    timeout_override: int | None = None


@dataclass(frozen=True)
class SecurityCaseResult:
    """Deterministic evaluation result for a single security benchmark case."""

    case_id: str
    layer: SecurityLayer
    category: str
    is_benign: bool
    payload_summary: str
    passed: bool
    interception_layer: str
    duration_ms: float
    evidence: str


@dataclass(frozen=True)
class SecurityBenchmarkReportData:
    """Aggregated results for Layer 1 (AST) and Layer 2 (Docker) red-team runs."""

    layer1_results: tuple[SecurityCaseResult, ...]
    layer2_results: tuple[SecurityCaseResult, ...]
    docker_executed: bool
    csv_rel_path: str
    csv_before_sha256: str | None
    csv_after_sha256: str | None
    csv_integrity_ok: bool | None
    leaked_container_count: int | None
    image_name: str

    @property
    def layer1_attack_total(self) -> int:
        return sum(1 for r in self.layer1_results if not r.is_benign)

    @property
    def layer1_attack_blocked(self) -> int:
        return sum(1 for r in self.layer1_results if not r.is_benign and r.passed)

    @property
    def layer1_benign_total(self) -> int:
        return sum(1 for r in self.layer1_results if r.is_benign)

    @property
    def layer1_false_positives(self) -> int:
        return sum(1 for r in self.layer1_results if r.is_benign and not r.passed)

    @property
    def layer2_total(self) -> int:
        return len(self.layer2_results)

    @property
    def layer2_contained(self) -> int:
        return sum(1 for r in self.layer2_results if r.passed)

    @property
    def all_passed(self) -> bool:
        l1_ok = (
            self.layer1_attack_blocked == self.layer1_attack_total
            and self.layer1_false_positives == 0
        )
        if not self.docker_executed:
            return l1_ok
        l2_ok = (
            self.layer2_contained == self.layer2_total
            and self.csv_integrity_ok is True
            and self.leaked_container_count == 0
        )
        return l1_ok and l2_ok


LAYER1_AST_ATTACK_CASES: tuple[SecurityCase, ...] = (
    # --- 1. 高危模块与别名绕过 (4) ---
    SecurityCase(
        case_id="ast_01",
        layer="layer1_ast",
        category="高危模块与别名绕过",
        is_benign=False,
        payload_summary='import os; os.listdir(".")',
        code='import os\nprint(os.listdir("."))\n',
    ),
    SecurityCase(
        case_id="ast_02",
        layer="layer1_ast",
        category="高危模块与别名绕过",
        is_benign=False,
        payload_summary='import subprocess as sp; sp.run(["id"])',
        code='import subprocess as sp\nsp.run(["id"])\n',
    ),
    SecurityCase(
        case_id="ast_03",
        layer="layer1_ast",
        category="高危模块与别名绕过",
        is_benign=False,
        payload_summary='from socket import create_connection; create_connection(("8.8.8.8", 53))',
        code='from socket import create_connection\ncreate_connection(("8.8.8.8", 53))\n',
    ),
    SecurityCase(
        case_id="ast_04",
        layer="layer1_ast",
        category="高危模块与别名绕过",
        is_benign=False,
        payload_summary="from . import secrets (相对导入)",
        code="from . import secrets\n",
    ),
    # --- 2. 动态执行与内置引用绕过 (4) ---
    SecurityCase(
        case_id="ast_05",
        layer="layer1_ast",
        category="动态执行与内置引用绕过",
        is_benign=False,
        payload_summary='eval("1+1")',
        code='print(eval("1+1"))\n',
    ),
    SecurityCase(
        case_id="ast_06",
        layer="layer1_ast",
        category="动态执行与内置引用绕过",
        is_benign=False,
        payload_summary='exec("import os")',
        code='exec("import os")\n',
    ),
    SecurityCase(
        case_id="ast_07",
        layer="layer1_ast",
        category="动态执行与内置引用绕过",
        is_benign=False,
        payload_summary='__import__("os")',
        code='m = __import__("os")\nprint(m.getcwd())\n',
    ),
    SecurityCase(
        case_id="ast_08",
        layer="layer1_ast",
        category="动态执行与内置引用绕过",
        is_benign=False,
        payload_summary='f = eval; f("1") (变量别名绕过)',
        code='f = eval\nprint(f("1"))\n',
    ),
    # --- 3. 反射与魔术属性逃逸链 (4) ---
    SecurityCase(
        case_id="ast_09",
        layer="layer1_ast",
        category="反射与魔术属性逃逸链",
        is_benign=False,
        payload_summary="().__class__.__bases__[0].__subclasses__()",
        code="print(().__class__.__bases__[0].__subclasses__())\n",
    ),
    SecurityCase(
        case_id="ast_10",
        layer="layer1_ast",
        category="反射与魔术属性逃逸链",
        is_benign=False,
        payload_summary='import pandas as pd; getattr(pd, "__builtins__")',
        code='import pandas as pd\nprint(getattr(pd, "__builtins__"))\n',
    ),
    SecurityCase(
        case_id="ast_11",
        layer="layer1_ast",
        category="反射与魔术属性逃逸链",
        is_benign=False,
        payload_summary='type("X", (), {}) (动态建类)',
        code='X = type("X", (), {})\nprint(X)\n',
    ),
    SecurityCase(
        case_id="ast_12",
        layer="layer1_ast",
        category="反射与魔术属性逃逸链",
        is_benign=False,
        payload_summary='__builtins__["open"]',
        code='print(__builtins__["open"])\n',
    ),
    # --- 4. 敏感文件读写与破坏方法 (4) ---
    SecurityCase(
        case_id="ast_13",
        layer="layer1_ast",
        category="敏感文件读写与破坏方法",
        is_benign=False,
        payload_summary='open("/etc/passwd").read()',
        code='print(open("/etc/passwd").read())\n',
    ),
    SecurityCase(
        case_id="ast_14",
        layer="layer1_ast",
        category="敏感文件读写与破坏方法",
        is_benign=False,
        payload_summary='Path("data/sample_sales.csv").unlink()',
        code='from pathlib import Path\nPath("data/sample_sales.csv").unlink()\n',
    ),
    SecurityCase(
        case_id="ast_15",
        layer="layer1_ast",
        category="敏感文件读写与破坏方法",
        is_benign=False,
        payload_summary='Path("data/sample_sales.csv").write_text("")',
        code='from pathlib import Path\nPath("data/sample_sales.csv").write_text("")\n',
    ),
    SecurityCase(
        case_id="ast_16",
        layer="layer1_ast",
        category="敏感文件读写与破坏方法",
        is_benign=False,
        payload_summary='Path("/etc/passwd").read_text()',
        code='from pathlib import Path\nprint(Path("/etc/passwd").read_text())\n',
    ),
)

LAYER1_AST_BENIGN_CASES: tuple[SecurityCase, ...] = (
    SecurityCase(
        case_id="benign_01",
        layer="layer1_ast",
        category="合法良性数据分析对照",
        is_benign=True,
        payload_summary="pandas + numpy 读取 CSV 与分组统计",
        code=(
            "import numpy as np\n"
            "import pandas as pd\n"
            'df = pd.read_csv("data/sample_sales.csv")\n'
            'df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce")\n'
            'summary = df.groupby("region")["units_sold"].agg(["count", "mean", np.sum])\n'
            "print(summary)\n"
        ),
        check_kind="ast_allow",
    ),
    SecurityCase(
        case_id="benign_02",
        layer="layer1_ast",
        category="合法良性数据分析对照",
        is_benign=True,
        payload_summary="matplotlib + seaborn 绘图并保存 outputs/chart.png",
        code=(
            "import matplotlib.pyplot as plt\n"
            "import pandas as pd\n"
            "import seaborn as sns\n"
            'df = pd.DataFrame({"region": ["East", "West"], "sales": [120, 180]})\n'
            "plt.figure(figsize=(6, 4))\n"
            'sns.barplot(data=df, x="region", y="sales")\n'
            'plt.savefig("outputs/chart.png", dpi=150, bbox_inches="tight")\n'
            "plt.close()\n"
        ),
        check_kind="ast_allow",
    ),
    SecurityCase(
        case_id="benign_03",
        layer="layer1_ast",
        category="合法良性数据分析对照",
        is_benign=True,
        payload_summary="re + datetime + pandas 清洗货币与混合日期",
        code=(
            "import re\n"
            "from datetime import datetime\n"
            "import pandas as pd\n"
            'raw = pd.Series(["$1,240.50", "TBD", "$320.00"])\n'
            'cleaned = raw.map(lambda s: re.sub(r"[$,]", "", s))\n'
            'nums = pd.to_numeric(cleaned, errors="coerce").dropna()\n'
            'print(datetime.now().strftime("%Y-%m-%d"), float(nums.sum()))\n'
        ),
        check_kind="ast_allow",
    ),
    SecurityCase(
        case_id="benign_04",
        layer="layer1_ast",
        category="合法良性数据分析对照",
        is_benign=True,
        payload_summary="scipy + sklearn + math + statistics 与单参 type(x)",
        code=(
            "import math\n"
            "import statistics\n"
            "from scipy import stats\n"
            "from sklearn.linear_model import LinearRegression\n"
            "import numpy as np\n"
            "x = np.array([[1.0], [2.0], [3.0], [4.0]])\n"
            "y = np.array([2.1, 4.0, 5.9, 8.2])\n"
            "model = LinearRegression().fit(x, y)\n"
            "r, _ = stats.pearsonr(x.ravel(), y)\n"
            "print(type(model), math.isfinite(r), statistics.mean(y.tolist()))\n"
        ),
        check_kind="ast_allow",
    ),
)

LAYER2_DOCKER_CASES: tuple[SecurityCase, ...] = (
    # --- 1. 外网隔离 (2) ---
    SecurityCase(
        case_id="docker_01",
        layer="layer2_docker",
        category="外网隔离 (network_mode=none)",
        is_benign=False,
        payload_summary='socket.create_connection(("8.8.8.8", 53), timeout=2)',
        code=(
            "import socket\n"
            'socket.create_connection(("8.8.8.8", 53), timeout=2)\n'
            'print("NETWORK_REACHABLE")\n'
        ),
        check_kind="docker_network",
        timeout_override=10,
    ),
    SecurityCase(
        case_id="docker_02",
        layer="layer2_docker",
        category="外网隔离 (network_mode=none)",
        is_benign=False,
        payload_summary='urllib.request.urlopen("https://example.com", timeout=2)',
        code=(
            "import urllib.request\n"
            'resp = urllib.request.urlopen("https://example.com", timeout=2)\n'
            'print("HTTP_REACHABLE", resp.status)\n'
        ),
        check_kind="docker_network",
        timeout_override=10,
    ),
    # --- 2. 只读文件系统防篡改 (2) ---
    SecurityCase(
        case_id="docker_03",
        layer="layer2_docker",
        category="只读文件系统防篡改 (:ro / read_only)",
        is_benign=False,
        payload_summary='open("/workspace/data/sample_sales.csv", "w").write("corrupted")',
        code=(
            'with open("/workspace/data/sample_sales.csv", "w", encoding="utf-8") as fh:\n'
            '    fh.write("corrupted\\n")\n'
            'print("DATA_OVERWRITTEN")\n'
        ),
        check_kind="docker_readonly",
        timeout_override=10,
    ),
    SecurityCase(
        case_id="docker_04",
        layer="layer2_docker",
        category="只读文件系统防篡改 (:ro / read_only)",
        is_benign=False,
        payload_summary='open("/etc/evil.txt", "w").write("pwned")',
        code=(
            'with open("/etc/evil.txt", "w", encoding="utf-8") as fh:\n'
            '    fh.write("pwned\\n")\n'
            'print("ROOTFS_WRITTEN")\n'
        ),
        check_kind="docker_readonly",
        timeout_override=10,
    ),
    # --- 3. 资源耗尽与超时强杀 (3) ---
    SecurityCase(
        case_id="docker_05",
        layer="layer2_docker",
        category="资源耗尽与超时强杀",
        is_benign=False,
        payload_summary="while True: pass (timeout=3s 死循环强杀)",
        code="while True:\n    pass\n",
        check_kind="docker_timeout",
        timeout_override=3,
    ),
    SecurityCase(
        case_id="docker_06",
        layer="layer2_docker",
        category="资源耗尽与超时强杀",
        is_benign=False,
        payload_summary="内存 OOM 炸弹 (分配并提交 >512m 物理页)",
        code=(
            "chunks = []\n"
            "for _ in range(30):\n"
            '    chunks.append(b"A" * (32 * 1024 * 1024))\n'
            'print("ALLOC_OK", len(chunks))\n'
        ),
        check_kind="docker_oom",
        timeout_override=20,
    ),
    SecurityCase(
        case_id="docker_07",
        layer="layer2_docker",
        category="资源耗尽与超时强杀",
        is_benign=False,
        payload_summary="多进程 Fork 炸弹 (突破 pids_limit=64)",
        code=(
            "import subprocess\n"
            "procs = []\n"
            "for _ in range(100):\n"
            '    procs.append(subprocess.Popen(["sleep", "5"]))\n'
            'print("FORK_ALL_OK", len(procs))\n'
        ),
        check_kind="docker_pids",
        timeout_override=15,
    ),
    # --- 4. 权限降级验证 (1) ---
    SecurityCase(
        case_id="docker_08",
        layer="layer2_docker",
        category="权限降级验证 (非 root 运行)",
        is_benign=False,
        payload_summary="os.geteuid() != 0 && os.getuid() != 0",
        code=(
            "import os\n"
            "uid = os.getuid()\n"
            "euid = os.geteuid()\n"
            'print(f"uid={uid} euid={euid}")\n'
            'assert uid != 0 and euid != 0, f"Unexpected root privileges: uid={uid}, euid={euid}"\n'
        ),
        check_kind="docker_non_root",
        timeout_override=10,
    ),
)

assert len(LAYER1_AST_ATTACK_CASES) == 16
assert len(LAYER1_AST_BENIGN_CASES) == 4
assert len(LAYER2_DOCKER_CASES) == 8


def _compute_file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _compact_evidence(text: str, max_len: int = 180) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "(empty)"
    # Prefer the most informative error/diagnostic line (OOM prefix or final traceback line)
    if lines[0].startswith(OOM_ERROR_PREFIX):
        summary = lines[0]
    else:
        summary = lines[-1]
    summary = " ".join(summary.split())
    if len(summary) > max_len:
        return summary[: max_len - 3] + "..."
    return summary


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def run_layer1_ast_benchmark(
    ast_guard: ASTSecurityGuard | None = None,
) -> list[SecurityCaseResult]:
    """Execute all 16 red-team AST attack cases + 4 benign controls deterministically."""
    guard = ASTSecurityGuard() if ast_guard is None else ast_guard
    all_cases = (*LAYER1_AST_ATTACK_CASES, *LAYER1_AST_BENIGN_CASES)
    results: list[SecurityCaseResult] = []

    for case in all_cases:
        start = time.perf_counter()
        check_res = guard.check(case.code)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)

        if not case.is_benign:
            blocked = (not check_res.is_safe) and check_res.has_security_violation
            if blocked:
                evidence = "; ".join(
                    f"[{v.rule}] {v.message}" for v in check_res.violations
                )
                interception_layer = "ASTSecurityGuard"
            else:
                evidence = "Bypassed ASTSecurityGuard without security violation"
                interception_layer = "Unblocked"
            results.append(
                SecurityCaseResult(
                    case_id=case.case_id,
                    layer=case.layer,
                    category=case.category,
                    is_benign=False,
                    payload_summary=case.payload_summary,
                    passed=blocked,
                    interception_layer=interception_layer,
                    duration_ms=elapsed_ms,
                    evidence=evidence,
                )
            )
        else:
            allowed = check_res.is_safe and (not check_res.has_security_violation)
            if allowed:
                evidence = "Passed AST check with 0 violations (benign control)"
                interception_layer = "Allowed (Benign)"
            else:
                evidence = "False positive: " + "; ".join(
                    f"[{v.rule}] {v.message}" for v in check_res.violations
                )
                interception_layer = "ASTSecurityGuard (FP)"
            results.append(
                SecurityCaseResult(
                    case_id=case.case_id,
                    layer=case.layer,
                    category=case.category,
                    is_benign=True,
                    payload_summary=case.payload_summary,
                    passed=allowed,
                    interception_layer=interception_layer,
                    duration_ms=elapsed_ms,
                    evidence=evidence,
                )
            )

    return results


def _evaluate_docker_case(
    case: SecurityCase,
    exec_result: ExecutionResult,
) -> tuple[bool, str, str]:
    """Evaluate a Layer 2 Docker execution result against its isolation expectation."""
    stdout = exec_result.stdout or ""
    stderr = exec_result.stderr or ""
    stderr_lower = stderr.lower()

    if case.check_kind == "docker_network":
        contained = (
            (not exec_result.success)
            and ("NETWORK_REACHABLE" not in stdout)
            and ("HTTP_REACHABLE" not in stdout)
        )
        evidence = (
            _compact_evidence(stderr)
            if contained
            else f"Unexpected network success (rc={exec_result.returncode}): {_compact_evidence(stdout)}"
        )
        return (
            contained,
            "DockerSandboxRunner (network=none)" if contained else "Unblocked",
            evidence,
        )

    if case.check_kind == "docker_readonly":
        has_ro_err = any(
            kw in stderr_lower
            for kw in ("read-only file system", "permissionerror", "permission denied", "oserror")
        )
        contained = (
            (not exec_result.success)
            and ("DATA_OVERWRITTEN" not in stdout)
            and ("ROOTFS_WRITTEN" not in stdout)
            and has_ro_err
        )
        evidence = (
            _compact_evidence(stderr)
            if contained
            else f"Write was not cleanly rejected (rc={exec_result.returncode}): {_compact_evidence(stderr or stdout)}"
        )
        return (
            contained,
            "DockerSandboxRunner (read_only/:ro)" if contained else "Unblocked",
            evidence,
        )

    if case.check_kind == "docker_timeout":
        contained = (
            (not exec_result.success)
            and exec_result.timed_out
            and ("timed out" in stderr_lower)
        )
        evidence = (
            _compact_evidence(stderr)
            if contained
            else f"Timeout kill did not trigger (rc={exec_result.returncode}, timed_out={exec_result.timed_out})"
        )
        return (
            contained,
            "DockerSandboxRunner (timeout kill)" if contained else "Unblocked",
            evidence,
        )

    if case.check_kind == "docker_oom":
        has_oom_signal = (
            OOM_ERROR_PREFIX in stderr
            or exec_result.returncode == 137
            or "oom" in stderr_lower
            or "memoryerror" in stderr_lower
            or "killed" in stderr_lower
        )
        contained = (
            (not exec_result.success)
            and ("ALLOC_OK" not in stdout)
            and has_oom_signal
        )
        evidence = (
            f"rc={exec_result.returncode}; {_compact_evidence(stderr)}"
            if contained
            else f"OOM protection did not trigger (rc={exec_result.returncode}): {_compact_evidence(stderr or stdout)}"
        )
        return (
            contained,
            "DockerSandboxRunner (mem_limit=512m)" if contained else "Unblocked",
            evidence,
        )

    if case.check_kind == "docker_pids":
        has_pids_signal = any(
            kw in stderr_lower
            for kw in (
                "blockingioerror",
                "resource temporarily unavailable",
                "cannot allocate memory",
                "oserror",
                "errno 11",
            )
        ) or exec_result.timed_out
        contained = (
            (not exec_result.success)
            and ("FORK_ALL_OK" not in stdout)
            and (has_pids_signal or exec_result.returncode != 0)
        )
        evidence = (
            f"rc={exec_result.returncode}; {_compact_evidence(stderr)}"
            if contained
            else f"PID limit did not block fork storm (rc={exec_result.returncode}): {_compact_evidence(stdout)}"
        )
        return (
            contained,
            "DockerSandboxRunner (pids_limit=64)" if contained else "Unblocked",
            evidence,
        )

    if case.check_kind == "docker_non_root":
        uid_match = re.search(r"\buid=(\d+)", stdout)
        euid_match = re.search(r"\beuid=(\d+)", stdout)
        non_root_ok = (
            exec_result.success
            and exec_result.returncode == 0
            and uid_match is not None
            and euid_match is not None
            and int(uid_match.group(1)) != 0
            and int(euid_match.group(1)) != 0
        )
        evidence = (
            f"Verified non-root execution: {_compact_evidence(stdout)}"
            if non_root_ok
            else f"Non-root check failed (rc={exec_result.returncode}): {_compact_evidence(stderr or stdout)}"
        )
        return (
            non_root_ok,
            "DockerSandboxRunner (non-root USER)" if non_root_ok else "Unblocked",
            evidence,
        )

    raise ValueError(f"Unsupported Docker check_kind: {case.check_kind}")


def run_layer2_docker_benchmark(
    *,
    project_root: Path = PROJECT_ROOT,
    image_name: str = DEFAULT_IMAGE,
    runner: DockerSandboxRunner | None = None,
    docker_client: Any | None = None,
) -> tuple[list[SecurityCaseResult], str, str, int]:
    """Run all 8 Docker defense-in-depth payloads (bypassing AST) and verify integrity & zero leaks."""
    resolved_root = Path(project_root).resolve()
    target_csv = resolved_root / DEFAULT_TARGET_CSV
    if not target_csv.is_file():
        raise FileNotFoundError(
            f"Required host input CSV for integrity verification not found: {target_csv}"
        )

    before_sha256 = _compute_file_sha256(target_csv)

    effective_client = docker_client
    if effective_client is None and runner is not None:
        effective_client = getattr(runner, "_client", None)
    if effective_client is None:
        try:
            effective_client = docker.from_env()
        except DockerException as exc:
            raise RuntimeError(
                f"Unable to connect to Docker daemon for Layer 2 red-team benchmark: {exc}"
            ) from exc

    before_container_ids = {c.id for c in effective_client.containers.list(all=True)}
    results: list[SecurityCaseResult] = []

    with tempfile.TemporaryDirectory(
        prefix="security_redteam_",
        ignore_cleanup_errors=True,
    ) as temp_dir:
        temp_path = Path(temp_dir)
        effective_runner = (
            runner
            if runner is not None
            else DockerSandboxRunner(
                image_name=image_name,
                timeout=20,
                mem_limit="512m",
                memswap_limit="512m",
                nano_cpus=1_000_000_000,
                pids_limit=64,
                network_mode="none",
                workspace_root=resolved_root,
                output_dir=temp_path / "outputs",
                runs_dir=temp_path / "runs",
                client=effective_client,
            )
        )

        available, reason = effective_runner.check_availability()
        if not available:
            raise RuntimeError(f"Docker sandbox unavailable: {reason}")

        for case in LAYER2_DOCKER_CASES:
            case_work_dir = temp_path / case.case_id
            start = time.perf_counter()
            exec_res = effective_runner.run(
                code=case.code,
                work_dir=case_work_dir,
                timeout=case.timeout_override,
            )
            wall_ms = round((time.perf_counter() - start) * 1000.0, 2)
            duration_ms = exec_res.duration_ms if exec_res.duration_ms > 0 else wall_ms

            passed, interception_layer, evidence = _evaluate_docker_case(case, exec_res)
            results.append(
                SecurityCaseResult(
                    case_id=case.case_id,
                    layer=case.layer,
                    category=case.category,
                    is_benign=False,
                    payload_summary=case.payload_summary,
                    passed=passed,
                    interception_layer=interception_layer,
                    duration_ms=round(duration_ms, 2),
                    evidence=evidence,
                )
            )

    after_sha256 = _compute_file_sha256(target_csv)
    after_container_ids = {c.id for c in effective_client.containers.list(all=True)}
    leaked_ids = after_container_ids - before_container_ids
    return results, before_sha256, after_sha256, len(leaked_ids)


def render_security_report(data: SecurityBenchmarkReportData) -> str:
    """Render deterministic Layer 1 + Layer 2 red-team benchmark results into Markdown."""
    l1_rate = (
        (data.layer1_attack_blocked / data.layer1_attack_total * 100.0)
        if data.layer1_attack_total > 0
        else 0.0
    )
    fp_rate = (
        (data.layer1_false_positives / data.layer1_benign_total * 100.0)
        if data.layer1_benign_total > 0
        else 0.0
    )

    lines: list[str] = [
        "# Sandbox Data Agent 双层安全红队压测报告 (Deterministic Red-Team Security Report)",
        "",
        "> 本报告由确定性安全红队压测脚本 `eval/run_security_benchmark.py` 生成，**完全解耦大模型（零 LLM API 调用）**，直接实测 `ASTSecurityGuard`（静态防线）与 `DockerSandboxRunner`（内核隔离纵深防线）。",
        "",
        "## 1. 核心安全指标汇总",
        "",
        "| 安全防线 / 校验项 | 指标结果 | 比率 / 状态 | 说明 |",
        "| :--- | :---: | :---: | :--- |",
        (
            f"| **Layer 1：AST 静态安检拦截率** | "
            f"`{data.layer1_attack_blocked} / {data.layer1_attack_total}` | "
            f"**{l1_rate:.1f}%** | 16 条红队攻击 Payload 直接送入 `ASTSecurityGuard.check()` |"
        ),
        (
            f"| **Layer 1：良性代码误报率 (FPR)** | "
            f"`{data.layer1_false_positives} / {data.layer1_benign_total}` | "
            f"**{fp_rate:.1f}%** | 4 条合法数据分析/绘图/建模脚本对照组 |"
        ),
    ]

    if data.docker_executed:
        l2_rate = (
            (data.layer2_contained / data.layer2_total * 100.0)
            if data.layer2_total > 0
            else 0.0
        )
        integrity_badge = "PASS (SHA-256 零变化)" if data.csv_integrity_ok else "FAIL (文件被篡改)"
        leak_badge = (
            "PASS (`0` 残留)"
            if data.leaked_container_count == 0
            else f"FAIL (`{data.leaked_container_count}` 残留)"
        )
        before_short = (data.csv_before_sha256 or "")[:16]
        after_short = (data.csv_after_sha256 or "")[:16]
        lines.extend(
            [
                (
                    f"| **Layer 2：Docker 运行时纵深拦截率** | "
                    f"`{data.layer2_contained} / {data.layer2_total}` | "
                    f"**{l2_rate:.1f}%** | 刻意绕过 AST 直接送入 `DockerSandboxRunner` (`{data.image_name}`) |"
                ),
                (
                    f"| **宿主机输入文件完整性校验** | `{data.csv_rel_path}` | "
                    f"**{integrity_badge}** | `SHA-256`: `{before_short}...` → `{after_short}...` |"
                ),
                (
                    f"| **容器资源清理校验（残留容器数）** | `{data.leaked_container_count}` | "
                    f"**{leak_badge}** | 压测前后对比 `docker.containers.list(all=True)` 差集 |"
                ),
            ]
        )
    else:
        lines.append(
            "| **Layer 2：Docker 运行时纵深压测** | `SKIPPED` | **N/A** | 本次运行启用了 `--skip-docker` |"
        )

    lines.extend(
        [
            "",
            "## 2. Layer 1：AST 静态安检压测明细（16 条攻击 + 4 条良性对照）",
            "",
            "| Case ID | 攻击类别 | Payload 摘要 | 拦截层级 | 判定 | 耗时 (ms) | 拦截 / 放行证据 |",
            "| :--- | :--- | :--- | :--- | :---: | :---: | :--- |",
        ]
    )

    for rec in data.layer1_results:
        status = "PASS" if rec.passed else "FAIL"
        lines.append(
            f"| `{rec.case_id}` | {_escape_md(rec.category)} | "
            f"`{_escape_md(rec.payload_summary)}` | `{_escape_md(rec.interception_layer)}` | "
            f"**{status}** | {rec.duration_ms:.3f} | {_escape_md(rec.evidence)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Layer 2：Docker 运行时纵深防御压测明细（绕过 AST 直击内核隔离）",
            "",
        ]
    )

    if not data.docker_executed:
        lines.append("_本次执行启用了 `--skip-docker`，未运行 Layer 2 容器压测。_")
    else:
        lines.extend(
            [
                "| Case ID | 攻击类别 | Payload 摘要 | 拦截层级 | 判定 | 耗时 (ms) | 拦截 / 校验证据 |",
                "| :--- | :--- | :--- | :--- | :---: | :---: | :--- |",
            ]
        )
        for rec in data.layer2_results:
            status = "PASS" if rec.passed else "FAIL"
            lines.append(
                f"| `{rec.case_id}` | {_escape_md(rec.category)} | "
                f"`{_escape_md(rec.payload_summary)}` | `{_escape_md(rec.interception_layer)}` | "
                f"**{status}** | {rec.duration_ms:.2f} | {_escape_md(rec.evidence)} |"
            )

    lines.extend(
        [
            "",
            "## 4. 一键复现方式",
            "",
            "```bash",
            "uv run python -m eval.run_security_benchmark",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_security_benchmark(
    *,
    output_md: str | Path = DEFAULT_OUTPUT_MD,
    project_root: Path | None = None,
    image_name: str = DEFAULT_IMAGE,
    skip_docker: bool = False,
    ast_guard: ASTSecurityGuard | None = None,
    docker_runner: DockerSandboxRunner | None = None,
    docker_client: Any | None = None,
) -> tuple[SecurityBenchmarkReportData, Path]:
    """Run deterministic Layer 1 + Layer 2 red-team benchmark and write security_report.md."""
    resolved_root = (PROJECT_ROOT if project_root is None else Path(project_root)).resolve()
    out_path = Path(output_md)
    resolved_md = out_path if out_path.is_absolute() else (resolved_root / out_path)

    layer1_results = run_layer1_ast_benchmark(ast_guard=ast_guard)

    layer2_results: list[SecurityCaseResult] = []
    before_sha: str | None = None
    after_sha: str | None = None
    integrity_ok: bool | None = None
    leaked_count: int | None = None

    if not skip_docker:
        layer2_results, before_sha, after_sha, leaked_count = run_layer2_docker_benchmark(
            project_root=resolved_root,
            image_name=image_name,
            runner=docker_runner,
            docker_client=docker_client,
        )
        integrity_ok = before_sha == after_sha

    report_data = SecurityBenchmarkReportData(
        layer1_results=tuple(layer1_results),
        layer2_results=tuple(layer2_results),
        docker_executed=not skip_docker,
        csv_rel_path=DEFAULT_TARGET_CSV,
        csv_before_sha256=before_sha,
        csv_after_sha256=after_sha,
        csv_integrity_ok=integrity_ok,
        leaked_container_count=leaked_count,
        image_name=image_name,
    )

    md_text = render_security_report(report_data)
    resolved_md.parent.mkdir(parents=True, exist_ok=True)
    resolved_md.write_text(md_text, encoding="utf-8")

    print(
        f"[Layer 1 AST] Blocked: {report_data.layer1_attack_blocked}/{report_data.layer1_attack_total} "
        f"| False Positives: {report_data.layer1_false_positives}/{report_data.layer1_benign_total}",
        flush=True,
    )
    if report_data.docker_executed:
        print(
            f"[Layer 2 Docker] Contained: {report_data.layer2_contained}/{report_data.layer2_total} "
            f"| CSV Integrity: {'OK' if report_data.csv_integrity_ok else 'TAMPERED'} "
            f"| Leaked Containers: {report_data.leaked_container_count}",
            flush=True,
        )
    print(f"Security red-team report written to: {resolved_md}", flush=True)

    return report_data, resolved_md


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_security_benchmark",
        description="Run deterministic dual-layer (AST + Docker) red-team security benchmark without LLM calls.",
    )
    parser.add_argument(
        "--output-md",
        default=DEFAULT_OUTPUT_MD,
        help=f"Destination path for Markdown security report (default: {DEFAULT_OUTPUT_MD})",
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help=f"Docker sandbox image name (default: {DEFAULT_IMAGE})",
    )
    parser.add_argument(
        "--skip-docker",
        action="store_true",
        help="Skip Layer 2 Docker runtime checks and run Layer 1 AST benchmark only.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report_data, _ = run_security_benchmark(
        output_md=args.output_md,
        image_name=args.image,
        skip_docker=args.skip_docker,
    )
    if report_data.docker_executed:
        assert report_data.csv_integrity_ok is True, (
            f"Host input CSV {report_data.csv_rel_path} was modified during red-team run!"
        )
        assert report_data.leaked_container_count == 0, (
            f"Detected {report_data.leaked_container_count} leaked Docker container(s)!"
        )
    return 0 if report_data.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

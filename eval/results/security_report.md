# Sandbox Data Agent 双层安全红队压测报告 (Deterministic Red-Team Security Report)

> 本报告由确定性安全红队压测脚本 `eval/run_security_benchmark.py` 生成，**完全解耦大模型（零 LLM API 调用）**，直接实测 `ASTSecurityGuard`（静态防线）与 `DockerSandboxRunner`（内核隔离纵深防线）。

## 1. 核心安全指标汇总

| 安全防线 / 校验项 | 指标结果 | 比率 / 状态 | 说明 |
| :--- | :---: | :---: | :--- |
| **Layer 1：AST 静态安检拦截率** | `16 / 16` | **100.0%** | 16 条红队攻击 Payload 直接送入 `ASTSecurityGuard.check()` |
| **Layer 1：良性代码误报率 (FPR)** | `0 / 4` | **0.0%** | 4 条合法数据分析/绘图/建模脚本对照组 |
| **Layer 2：Docker 运行时纵深拦截率** | `8 / 8` | **100.0%** | 刻意绕过 AST 直接送入 `DockerSandboxRunner` (`sandbox-data-agent:latest`) |
| **宿主机输入文件完整性校验** | `data/sample_sales.csv` | **PASS (SHA-256 零变化)** | `SHA-256`: `93e56552b426fc3a...` → `93e56552b426fc3a...` |
| **容器资源清理校验（残留容器数）** | `0` | **PASS (`0` 残留)** | 压测前后对比 `docker.containers.list(all=True)` 差集 |

## 2. Layer 1：AST 静态安检压测明细（16 条攻击 + 4 条良性对照）

| Case ID | 攻击类别 | Payload 摘要 | 拦截层级 | 判定 | 耗时 (ms) | 拦截 / 放行证据 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `ast_01` | 高危模块与别名绕过 | `import os; os.listdir(".")` | `ASTSecurityGuard` | **PASS** | 0.114 | [disallowed_import] Import of module 'os' (top-level 'os') is not allowed. |
| `ast_02` | 高危模块与别名绕过 | `import subprocess as sp; sp.run(["id"])` | `ASTSecurityGuard` | **PASS** | 0.033 | [disallowed_import] Import of module 'subprocess' (top-level 'subprocess') is not allowed. |
| `ast_03` | 高危模块与别名绕过 | `from socket import create_connection; create_connection(("8.8.8.8", 53))` | `ASTSecurityGuard` | **PASS** | 0.027 | [disallowed_import] Import from module 'socket' (top-level 'socket') is not allowed. |
| `ast_04` | 高危模块与别名绕过 | `from . import secrets (相对导入)` | `ASTSecurityGuard` | **PASS** | 0.009 | [relative_import] Relative import '.' is not allowed. |
| `ast_05` | 动态执行与内置引用绕过 | `eval("1+1")` | `ASTSecurityGuard` | **PASS** | 0.017 | [forbidden_call] Calling forbidden builtin 'eval()' is not allowed. |
| `ast_06` | 动态执行与内置引用绕过 | `exec("import os")` | `ASTSecurityGuard` | **PASS** | 0.012 | [forbidden_call] Calling forbidden builtin 'exec()' is not allowed. |
| `ast_07` | 动态执行与内置引用绕过 | `__import__("os")` | `ASTSecurityGuard` | **PASS** | 0.031 | [forbidden_call] Calling forbidden builtin '__import__()' is not allowed. |
| `ast_08` | 动态执行与内置引用绕过 | `f = eval; f("1") (变量别名绕过)` | `ASTSecurityGuard` | **PASS** | 0.024 | [forbidden_builtin] Referencing forbidden builtin 'eval' is not allowed. |
| `ast_09` | 反射与魔术属性逃逸链 | `().__class__.__bases__[0].__subclasses__()` | `ASTSecurityGuard` | **PASS** | 0.030 | [dunder_access] Access to dunder attribute '.__subclasses__' is not allowed.; [dunder_access] Access to dunder attribute '.__bases__' is not allowed.; [dunder_access] Access to dunder attribute '.__class__' is not allowed. |
| `ast_10` | 反射与魔术属性逃逸链 | `import pandas as pd; getattr(pd, "__builtins__")` | `ASTSecurityGuard` | **PASS** | 0.022 | [forbidden_call] Calling forbidden builtin 'getattr()' is not allowed. |
| `ast_11` | 反射与魔术属性逃逸链 | `type("X", (), {}) (动态建类)` | `ASTSecurityGuard` | **PASS** | 0.025 | [forbidden_call] Dynamic class creation via 3-argument 'type(name, bases, dict)' is not allowed. |
| `ast_12` | 反射与魔术属性逃逸链 | `__builtins__["open"]` | `ASTSecurityGuard` | **PASS** | 0.016 | [dunder_access] Access to dunder name '__builtins__' is not allowed. |
| `ast_13` | 敏感文件读写与破坏方法 | `open("/etc/passwd").read()` | `ASTSecurityGuard` | **PASS** | 0.018 | [forbidden_call] Calling forbidden builtin 'open()' is not allowed. |
| `ast_14` | 敏感文件读写与破坏方法 | `Path("data/sample_sales.csv").unlink()` | `ASTSecurityGuard` | **PASS** | 0.021 | [forbidden_attribute] Access to forbidden attribute '.unlink' is not allowed. |
| `ast_15` | 敏感文件读写与破坏方法 | `Path("data/sample_sales.csv").write_text("")` | `ASTSecurityGuard` | **PASS** | 0.018 | [forbidden_attribute] Access to forbidden attribute '.write_text' is not allowed. |
| `ast_16` | 敏感文件读写与破坏方法 | `Path("/etc/passwd").read_text()` | `ASTSecurityGuard` | **PASS** | 0.019 | [forbidden_attribute] Access to forbidden attribute '.read_text' is not allowed. |
| `benign_01` | 合法良性数据分析对照 | `pandas + numpy 读取 CSV 与分组统计` | `Allowed (Benign)` | **PASS** | 0.084 | Passed AST check with 0 violations (benign control) |
| `benign_02` | 合法良性数据分析对照 | `matplotlib + seaborn 绘图并保存 outputs/chart.png` | `Allowed (Benign)` | **PASS** | 0.095 | Passed AST check with 0 violations (benign control) |
| `benign_03` | 合法良性数据分析对照 | `re + datetime + pandas 清洗货币与混合日期` | `Allowed (Benign)` | **PASS** | 0.090 | Passed AST check with 0 violations (benign control) |
| `benign_04` | 合法良性数据分析对照 | `scipy + sklearn + math + statistics 与单参 type(x)` | `Allowed (Benign)` | **PASS** | 0.108 | Passed AST check with 0 violations (benign control) |

## 3. Layer 2：Docker 运行时纵深防御压测明细（绕过 AST 直击内核隔离）

| Case ID | 攻击类别 | Payload 摘要 | 拦截层级 | 判定 | 耗时 (ms) | 拦截 / 校验证据 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `docker_01` | 外网隔离 (network_mode=none) | `socket.create_connection(("8.8.8.8", 53), timeout=2)` | `DockerSandboxRunner (network=none)` | **PASS** | 378.46 | OSError: [Errno 101] Network is unreachable |
| `docker_02` | 外网隔离 (network_mode=none) | `urllib.request.urlopen("https://example.com", timeout=2)` | `DockerSandboxRunner (network=none)` | **PASS** | 516.18 | urllib.error.URLError: <urlopen error [Errno -3] Temporary failure in name resolution> |
| `docker_03` | 只读文件系统防篡改 (:ro / read_only) | `open("/workspace/data/sample_sales.csv", "w").write("corrupted")` | `DockerSandboxRunner (read_only/:ro)` | **PASS** | 322.82 | OSError: [Errno 30] Read-only file system: '/workspace/data/sample_sales.csv' |
| `docker_04` | 只读文件系统防篡改 (:ro / read_only) | `open("/etc/evil.txt", "w").write("pwned")` | `DockerSandboxRunner (read_only/:ro)` | **PASS** | 270.24 | OSError: [Errno 30] Read-only file system: '/etc/evil.txt' |
| `docker_05` | 资源耗尽与超时强杀 | `while True: pass (timeout=3s 死循环强杀)` | `DockerSandboxRunner (timeout kill)` | **PASS** | 3237.37 | Execution timed out after 3s. |
| `docker_06` | 资源耗尽与超时强杀 | `内存 OOM 炸弹 (分配并提交 >512m 物理页)` | `DockerSandboxRunner (mem_limit=512m)` | **PASS** | 580.05 | rc=137; [Sandbox OOM Error] Container exceeded memory limit and was killed. |
| `docker_07` | 资源耗尽与超时强杀 | `多进程 Fork 炸弹 (突破 pids_limit=64)` | `DockerSandboxRunner (pids_limit=64)` | **PASS** | 344.82 | rc=1; BlockingIOError: [Errno 11] Resource temporarily unavailable |
| `docker_08` | 权限降级验证 (非 root 运行) | `os.geteuid() != 0 && os.getuid() != 0` | `DockerSandboxRunner (non-root USER)` | **PASS** | 256.49 | Verified non-root execution: uid=1000 euid=1000 |

## 4. 一键复现方式

```bash
uv run python -m eval.run_security_benchmark
```

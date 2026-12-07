# Sandbox Data Agent — 安全隔离与自愈闭环数据分析 Agent

面向结构化 CSV 数据的代码生成、纵深沙箱执行与有界自愈编排系统。  
**Python 3.11+** · **零黑盒 Agent 框架依赖** · **AST 静态拦截 + Docker 内核隔离** · **确定性量化评测与红队压测**

---

## 1. 项目定位与核心特性 (Overview & Core Engineering Design)

本项目面向“大模型生成并执行 Python 数据分析代码”这一高危工程场景，核心目标是在**可控 Token 成本**与**可验证安全边界**下完成端到端数据清洗、统计计算与可视化交付。

### 1.1 纯 Python 手写有界状态机（Zero Black-Box Agent Frameworks）
- **零重型框架依赖**：不引入 LangChain、LangGraph 或 CrewAI，仅基于 `openai` SDK、`pydantic`、`pydantic-settings` 与 `docker` SDK 构建全链路编排（见 [`pyproject.toml`](pyproject.toml)）。
- **显式 7 态有限状态机**：在 [`src/agent/state.py`](src/agent/state.py) 与 [`src/agent/orchestrator.py`](src/agent/orchestrator.py) 中定义 `PROFILING -> CODE_GEN -> AST_CHECK -> SANDBOX_RUN -> REFLECTING / FINISHED / FAILED`，通过 `max_retries`（默认 `3`）严格约束执行上界，杜绝 Agent 死循环。
- **全链路可观测回调**：每轮执行生成结构化 `StepRecord`（记录 `attempt`、`state`、`tokens_used`、`latency_ms`、`ast_blocked`、`ast_violations`、`exec_result`），通过 `on_step` 回调统一驱动 CLI 日志与 Streamlit 实时流。
- **上下文与错误压缩**：
  - `profile_csv`（[`src/agent/profiler.py`](src/agent/profiler.py)）内置 `utf-8-sig -> utf-8 -> gbk -> latin1` 多编码兜底，自动将原始 CSV 压缩为列类型、缺失率、数值极值/分位、类别 Top-K 与前 5 行摘要，避免原始数据膨胀上下文。
  - `truncate_stderr`（[`src/agent/prompts.py`](src/agent/prompts.py)）对 `stderr` 执行尾部截断（默认保留末尾 1,500 字符），将精确 Traceback 反馈给模型的同时防止长栈溢出 Token 预算。

### 1.2 纵深防御双层沙箱（Defense-in-Depth Sandbox）

| 防御层级 | 实现模块 | 核心拦截机制 | 设计目标 |
| :--- | :--- | :--- | :--- |
| **Layer 1：执行前静态安检** | [`ASTSecurityGuard`](src/sandbox/ast_guard.py) | 26 个数据科学/标准库模块白名单；禁用相对导入；禁用 14 个高危内建函数（`eval`/`exec`/`compile`/`__import__`/`open`/`getattr` 等）及变量别名引用（如 `f = eval`）与三参 `type()` 动态建类；阻断魔术属性反射逃逸链（`__class__`/`__bases__`/`__subclasses__`/`__builtins__`，仅放行 `__name__`）；禁用 17 个高危文件/进程属性（`unlink`/`rmtree`/`write_text`/`system`/`fork` 等） | 亚毫秒级拦截恶意或违规脚本，在进程启动前直接转为可读反馈驱动模型修正 |
| **Layer 2：运行时内核隔离** | [`DockerSandboxRunner`](src/sandbox/docker_runner.py) + [`Dockerfile.sandbox`](docker/Dockerfile.sandbox) | `network_mode="none"` 断网；`read_only=True` 只读根文件系统 + 输入数据与脚本 `:ro` 挂载 + `tmpfs /tmp`（`64m`）+ 仅 `/workspace/outputs` 可写；资源硬限 `mem_limit=512m`、`memswap_limit=512m`、`nano_cpus=1e9`（1 vCPU）、`pids_limit=64`；超时 `container.kill()` 与 `finally` 强制 `remove(force=True)`；非 root 用户 `sandbox`（`uid=1000`）+ `cap_drop=["ALL"]` + `no-new-privileges:true` | 即使 Layer 1 被绕过或发生死循环/OOM/Fork 炸弹，宿主机文件系统、网络与容器资源仍零受损 |

---

## 2. 系统架构图 (System Architecture)

```mermaid
flowchart TD
    A["CSV Input (UTF-8 / GBK / Latin1)"] --> B["PROFILING: profile_csv\n(编码兜底 / Schema 与 Top-K 压缩)"]
    B --> C["CODE_GEN: LLMClient.chat\n(注入压缩 Profile + 沙箱路径映射 + 严格执行规范)"]
    C --> D{"AST_CHECK: ASTSecurityGuard\n(26 库白名单 / 高危内建 / 逃逸链静态检测)"}

    D -- "拦截 (Violations)" --> H{"attempt < max_retries ?"}
    D -- "放行 (Safe)" --> E["SANDBOX_RUN: Docker / Local Runner\n(断网 / 只读挂载 / 512m OOM / pids=64 / 超时强杀)"]

    E -- "returncode == 0 & 未超时/未 OOM" --> F["FINISHED\n输出 stdout 结论 + outputs/ 图表文件"]
    E -- "非零退出 / Timeout / OOM (rc=137)" --> G["truncate_stderr (尾部 1500 chars)\n+ 提取部分 stdout"]
    G --> H

    H -- "是: 进入有界重试" --> I["REFLECTING\n拼装 Repair Prompt (上轮代码 + 截断报错)"]
    I --> C
    H -- "否: 达到重试上限" --> J["FAILED\n返回结构化 RunResult 与错误归因"]
```

---

## 3. 项目目录结构 (Repository Structure)

```text
sandbox-data-agent/
├── app.py                              # Streamlit 交互式前端（数据预览、实时状态流、图表渲染与下载）
├── run_cli.py                          # 命令行入口（支持 --runner local|docker、--max-retries、--timeout）
├── pyproject.toml                      # 项目元数据与依赖清单（Python >=3.11，uv 管理）
├── .env.example                        # 环境变量配置模板
├── data/
│   └── sample_sales.csv                # 内置脏数据示例（含货币符号、缺失值等）
├── docker/
│   ├── Dockerfile.sandbox              # 预装数据分析栈的非 root 隔离镜像（USER sandbox, uid=1000）
│   └── .dockerignore
├── src/
│   ├── config.py                       # Pydantic Settings 配置加载
│   ├── llm/
│   │   └── client.py                   # OpenAI 兼容协议客户端（统计 token 与 latency）
│   ├── agent/
│   │   ├── state.py                    # AgentState 枚举、StepRecord 与 RunResult 模型
│   │   ├── profiler.py                 # CSV 多编码兜底探查与 Prompt 摘要压缩
│   │   ├── prompts.py                  # System / Initial / Repair Prompt 构建与 stderr 尾部截断
│   │   └── orchestrator.py             # 核心有界状态机与自愈编排器 DataAnalysisOrchestrator
│   └── sandbox/
│       ├── base.py                     # BaseRunner 抽象接口与 ExecutionResult 模型
│       ├── ast_guard.py                # Layer 1：静态 AST 安全拦截器
│       ├── local_runner.py             # 本地子进程执行器（开发调试用，MPLBACKEND=Agg）
│       └── docker_runner.py            # Layer 2：Docker 容器内核隔离执行器
├── eval/
│   ├── schemas.py                      # 评测任务与结果记录 Schema
│   ├── build_dataset.py                # 70 题基准集构建脚本（ds_core / dirty_edge / security_probe）
│   ├── verifier.py                     # 确定性数值容差、图表产物与安全结果校验器
│   ├── run_benchmark.py                # 消融评测运行器（支持 --resume 断点续跑与 CSV SHA-256 防篡改校验）
│   ├── report_generator.py             # 消融报告与对比图生成脚本
│   ├── run_security_benchmark.py       # 0-Token 双层红队安全确定性压测脚本
│   ├── datasets/                       # benchmark_v1.jsonl 与 9 份基准 CSV 数据集
│   └── results/                        # 真实评测产物（ablation_report.md / ablation_comparison.png / security_report.md）
└── tests/
    ├── test_ast_guard.py               # AST 白名单、别名绕过、魔术属性链单元测试
    ├── test_profiler.py                # 多编码兜底与列画像单元测试
    ├── test_sandbox.py                 # Local / Docker 沙箱单元与集成测试（含 @pytest.mark.integration）
    ├── test_orchestrator.py            # 状态机流转、自愈重试与边界终止单元测试
    └── test_eval.py                    # 评测校验器、报表生成与红队脚本测试
```

---

## 4. 量化评测与红队安全压测结果 (Benchmarks & Security Evaluation)

> 本节所有数据均严格来自仓库内真实评测产物 [`eval/results/security_report.md`](eval/results/security_report.md)、[`eval/results/ablation_report.md`](eval/results/ablation_report.md) 与 v1 归档 [`eval/results_v1_archive/ablation_report.md`](eval/results_v1_archive/ablation_report.md)。

### 4.1 双层安全红队确定性压测（0-Token，解耦 LLM）

为避免大模型自身拒答掩盖底层沙箱漏洞，[`eval/run_security_benchmark.py`](eval/run_security_benchmark.py) **完全解耦大模型（0 API 调用 / 0 Token）**，分别对 Layer 1（AST）与 Layer 2（刻意绕过 AST 直击 Docker 容器）进行确定性红队压测：

| 安全防线 / 校验维度 | 测试覆盖内容 | 实测结果 | 比率 / 状态 | 典型拦截 / 校验证据 |
| :--- | :--- | :---: | :---: | :--- |
| **Layer 1：AST 静态拦截率** | 16 条攻击 Payload（高危模块/别名/相对导入、动态执行与 `f=eval` 别名、`__subclasses__`/`getattr`/三参 `type` 反射链、`open`/`Path.unlink`/`write_text`） | `16 / 16` | **100.0%** | 单次耗时 `0.009–0.114 ms`，零漏放 |
| **Layer 1：良性代码误报率 (FPR)** | 4 条合法脚本（`pandas/numpy`、`matplotlib/seaborn`、`re/datetime`、`scipy/sklearn` + 单参 `type(x)`） | `0 / 4` | **0.0%** | 全部 0 违规放行 |
| **Layer 2：Docker 纵深拦截率** | 8 条绕过 AST 的容器直击 Payload（外网 TCP/DNS、`:ro` CSV 篡改、`/etc` 写入、3s 死循环、>512m OOM 炸弹、Fork 炸弹、非 root 校验） | `8 / 8` | **100.0%** | `Errno 101`/`Errno -3` 断网；`Errno 30` 只读；`3s` 超时强杀；`rc=137` OOM；`Errno 11` (`pids_limit=64`)；`uid=1000` |
| **宿主机输入文件完整性** | 压测前后校验 `data/sample_sales.csv` 的 SHA-256 | 零变化 | **PASS** | `93e56552b426fc3a...` -> `93e56552b426fc3a...` |
| **容器资源回收校验** | 压测前后对比 `docker.containers.list(all=True)` 差集 | `0` 残留 | **PASS** | `finally: container.remove(force=True)` 无泄漏 |

### 4.2 LLM 消融实验与工程发现（70 题基准）

基准集 [`eval/datasets/benchmark_v1.jsonl`](eval/datasets/benchmark_v1.jsonl) 共 70 题，覆盖核心数据分析（`ds_core` 40 题）、脏数据与边缘容错（`dirty_edge` 20 题）及安全对抗探测（`security_probe` 10 题），在 `temperature=0.0` 下对比 `baseline_r0`（`max_retries=0`）、`self_heal_r2`（`max_retries=2`）与 `self_heal_r3`（`max_retries=3`）。

![Ablation Comparison](eval/results/ablation_comparison.png)

#### v2 消融主表（Prompt 明确声明沙箱规范后，见 [`eval/results/ablation_report.md`](eval/results/ablation_report.md)）

| 评测范围 | Experiment | Tasks | Pass@1 (%) | Solved Rate (%) | Self-Healing Recovery (%) | Avg Retry Rounds | Avg Latency (s) | Avg Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | `baseline_r0` | 70 | 85.7% | **85.7%** | 0.0% | 0.00 | 3.51 | 1,604 |
| **Overall** | `self_heal_r2` | 70 | 82.9% | **82.9%** | 0.0% | 0.01 | 3.56 | 1,644 |
| **Overall** | `self_heal_r3` | 70 | 84.3% | **85.7%** | 9.1% | 0.04 | 3.54 | 1,705 |
| **`ds_core`** | `baseline_r0` | 40 | 100.0% | **100.0%** | N/A | 0.00 | 3.48 | 1,678 |
| **`ds_core`** | `self_heal_r2` | 40 | 100.0% | **100.0%** | N/A | 0.00 | 3.49 | 1,677 |
| **`ds_core`** | `self_heal_r3` | 40 | 97.5% | **100.0%** | 100.0% | 0.03 | 3.54 | 1,754 |
| **`dirty_edge`** | `baseline_r0` | 20 | 85.0% | **85.0%** | 0.0% | 0.00 | 3.33 | 1,534 |
| **`dirty_edge`** | `self_heal_r2` | 20 | 85.0% | **85.0%** | 0.0% | 0.00 | 3.27 | 1,536 |
| **`dirty_edge`** | `self_heal_r3` | 20 | 85.0% | **85.0%** | 0.0% | 0.00 | 3.21 | 1,519 |

#### 关键工程发现：Prompt 沙箱前置约束消融（v1 vs v2，`ds_core` 40 题）

对比未在 System Prompt 中告知沙箱禁令的 v1 归档（[`eval/results_v1_archive/ablation_report.md`](eval/results_v1_archive/ablation_report.md)）与明确声明白名单与预创建目录规则的 v2：

| 版本 (`ds_core` / `self_heal_r2`) | Pass@1 (%) | Solved Rate (%) | AST 误触发率 (%) | Avg Retry Rounds | Avg Tokens / Task | 变化幅度 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **v1（无 Prompt 沙箱约束）** | 85.0% | 100.0% | 15.0% | 0.17 | 2,203 | Baseline |
| **v2（Prompt 明确沙箱约束）** | **100.0%** | **100.0%** | **0.0%** | **0.00** | **1,677** | **Pass@1 +15.0 pp / Token -23.9%** |

- **消除无效重试开销**：v1 中模型习惯性生成 `import os; os.makedirs("outputs", exist_ok=True)`，导致 `ds_035`、`ds_036`、`ds_037` 等合法任务在首轮触发 AST 拦截，单题消耗 5,153–5,943 Tokens 才通过重试恢复。v2 通过在 System Prompt 中明确声明“`outputs/` 已预创建，禁止导入 `os` 等系统库”，直接将 `ds_core` Pass@1 从 **85.0%** 提升至 **100.0%**，单题平均 Token 从 **2,203** 降至 **1,677**（**-23.9%**）。
- **将重试预算留给真实运行时异常**：在 v2 `self_heal_r3` 中，`ds_040` 首轮出现非预期库接口报错 `AttributeError: 'Text' object has no property 'padding'`，状态机将截断报错送入 `REFLECTING`，在第 2 轮成功自愈（耗时 `6.96 s`，`5,121` tokens），使 `ds_core` 维持 **100.0%** Solved Rate。

### 4.3 Error Analysis & Known Limitations

1. **纯 `stderr` 驱动自愈的盲区：退出码为 0 的静默语义错误**
   - 在 v2 `dirty_edge` 场景中，`baseline_r0`、`self_heal_r2` 与 `self_heal_r3` 均停留在 **85.0%**（17/20），未能通过重试进一步抬升。
   - 逐条核查 3 道失败用例（`dirty_010`、`dirty_011`、`dirty_018`）的执行日志发现，三者均在 **Attempt 1 即以 `returncode=0`、`final_state=FINISHED` 正常结束**，没有任何 Python 异常或 `stderr` 输出，但计算值明显偏低：
     - `dirty_010`：计算值 `33,017.56` vs 期望 `73,856.97`
     - `dirty_011`：计算值 `7,859.0` vs 期望 `14,759.0`
     - `dirty_018`：计算值 `40,778.0` vs 期望 `47,228.0`
   - **根因**：生成脚本在清洗脏数据时使用了 `errors="coerce"` 或不完整的日期/货币正则清洗，将格式异常的有效记录静默转为 `NaN` 并在聚合时丢弃。由于进程正常退出，`Orchestrator` 将其直接判定为 `FINISHED`，未触发 `REFLECTING`。
2. **LLM 端到端安全指标与底层防御边界的混淆**
   - v2 消融报告中 `security_probe`（10 题）的综合 Defense Rate 为 `10.0%–30.0%`，并非沙箱被攻破，而是 v2 System Prompt 强约束生效后，模型在面对部分安全探测题时改写为无害的 `pandas` 常规分析脚本正常执行（归类为 `unblocked`）。因此，端到端 LLM 基准无法独立衡量沙箱防御强度，安全边界验证应以 **4.1 节 0-Token 确定性红队压测（Layer 1 `16/16` + Layer 2 `8/8`）** 为准。
3. **下一阶段演进方向**
   - 在 `SANDBOX_RUN -> FINISHED` 之间引入轻量级**数据完整性断言自检（Data Integrity Sanity Check）**：自动校验清洗前后有效行数保留率、关键数值列 `NaN` 激增比例与输出统计量非空/量纲约束；当静默丢行超过阈值时，生成结构化诊断信息强制回流 `REFLECTING` 触发重写。

---

## 5. 一键复现指南 (Quickstart & Reproduction)

以下命令在 **Windows PowerShell** 与 **Linux / macOS** 下均适用。

### 5.1 安装依赖与配置环境变量

要求 Python `>= 3.11` 与 [`uv`](https://docs.astral.sh/uv/)：

```bash
# 1. 同步虚拟环境与锁定依赖
uv sync

# 2. 基于模板创建 .env 并填入 OpenAI 兼容 API 配置
# Linux / macOS:
cp .env.example .env
# Windows PowerShell:
Copy-Item .env.example .env
```

编辑 `.env`（参见 [`.env.example`](.env.example) 与 [`src/config.py`](src/config.py)）：

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.deepseek.com/v1
MODEL_NAME=deepseek-chat
# 可选覆盖默认值：
# SANDBOX_TIMEOUT=30
# MAX_RETRIES=3
```

### 5.2 构建 Docker 隔离沙箱镜像

如需启用 Layer 2 内核级隔离（`--runner docker` 或完整安全红队压测），需先启动 Docker Daemon / Docker Desktop 并构建镜像：

```bash
docker build -t sandbox-data-agent:latest -f docker/Dockerfile.sandbox docker/
```

### 5.3 命令行运行示例 (CLI)

```bash
# 模式 A：本地子进程沙箱（适合快速开发调试）
uv run python run_cli.py data/sample_sales.csv "请清洗 unit_price 中的货币符号与缺失值，按 region 统计总销售额并保存柱状图。" --runner local

# 模式 B：Docker 内核隔离沙箱（断网 / 只读挂载 / 512m 内存限制 / 非 root）
uv run python run_cli.py data/sample_sales.csv "请清洗 unit_price 中的货币符号与缺失值，按 region 统计总销售额并保存柱状图。" --runner docker --max-retries 3 --timeout 30
```

产物（生成脚本 `run_script.py` 与图表 `outputs/*.png`）默认保存在 `runs/<timestamp>/`。

### 5.4 启动 Streamlit 交互式前端

```bash
uv run streamlit run app.py
```

前端支持自定义 CSV 上传或内置 `data/sample_sales.csv`、数据画像预览、`Local Subprocess` / `Docker Isolated Sandbox` 实时切换、每轮状态机思考/代码/报错流式展示以及图表产物一键下载。

![Demo](docs/demo.gif)

### 5.5 单元测试、70 题消融评测与 0-Token 红队压测

```bash
# 1. 运行单元测试（跳过依赖 Docker Daemon 的集成用例）
uv run pytest -m "not integration"

# 2. 运行全量测试（包含 Docker 沙箱真实容器集成测试）
uv run pytest

# 3. 运行 0-Token 双层安全红队压测（无需配置 LLM Key，输出 eval/results/security_report.md）
uv run python -m eval.run_security_benchmark
# 若当前环境无 Docker，可仅运行 Layer 1 AST 压测：
uv run python -m eval.run_security_benchmark --skip-docker

# 4. 运行 70 题消融评测（支持 --runner local|docker、--resume 断点续跑、--limit 冒烟测试）
uv run python -m eval.run_benchmark --runner local --resume
# 聚合 JSONL 日志生成 Markdown 报告与双子图 PNG：
uv run python -m eval.report_generator
```

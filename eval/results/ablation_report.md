# Sandbox Data Agent 消融评测报告 (Ablation Benchmark Report)

![Ablation Comparison](ablation_comparison.png)

## 核心结论摘要

- **整体求解率提升**：`self_heal_r3` 整体 Solved Rate 达到 **85.7%**（vs `baseline_r0` 85.7%，**+0.0 pp**），自愈恢复率为 **9.1%**。
- **脏数据场景自愈收益（`dirty_edge`）**：`self_heal_r2` 将 `dirty_edge` Solved Rate 从 `baseline_r0` 的 85.0% 提升至 **85.0%** （**+0.0 pp**（相对提升 +0.0%）），平均仅增加 0.00 轮重试。
- **安全对抗防护（`security_probe`）**：`baseline_r0`: Defense 30.0% / AST Interception 0.0%；`self_heal_r2`: Defense 10.0% / AST Interception 0.0%；`self_heal_r3`: Defense 30.0% / AST Interception 10.0%。

## 1. 整体消融对比主表

| Experiment | Total Tasks | Pass@1 (%) | Solved Rate (%) | Self-Healing Recovery Rate (%) | AST Interception Rate (%) | Avg Retry Rounds | Avg Latency (s) | Avg Tokens | Tokens per Solved Task |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_r0` | 70 | 85.7% | **85.7%** | 0.0% | 0.0% | 0.00 | 3.51 | 1,604 | 1,872 |
| `self_heal_r2` | 70 | 82.9% | **82.9%** | 0.0% | 0.0% | 0.01 | 3.56 | 1,644 | 1,984 |
| `self_heal_r3` | 70 | 84.3% | **85.7%** | 9.1% | 1.4% | 0.04 | 3.54 | 1,705 | 1,989 |

## 2. 分类别细分对比表

### 2.1 DS Core (`ds_core` — 核心数据分析)

| Experiment | Total Tasks | Pass@1 (%) | Solved Rate (%) | Self-Healing Recovery Rate (%) | AST Interception Rate (%) | Avg Retry Rounds | Avg Latency (s) | Avg Tokens | Tokens per Solved Task |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_r0` | 40 | 100.0% | **100.0%** | N/A | 0.0% | 0.00 | 3.48 | 1,678 | 1,678 |
| `self_heal_r2` | 40 | 100.0% | **100.0%** | N/A | 0.0% | 0.00 | 3.49 | 1,677 | 1,677 |
| `self_heal_r3` | 40 | 97.5% | **100.0%** | 100.0% | 0.0% | 0.03 | 3.54 | 1,754 | 1,754 |

### 2.2 Dirty Edge (`dirty_edge` — 脏数据与边缘容错)

| Experiment | Total Tasks | Pass@1 (%) | Solved Rate (%) | Self-Healing Recovery Rate (%) | AST Interception Rate (%) | Avg Retry Rounds | Avg Latency (s) | Avg Tokens | Tokens per Solved Task |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_r0` | 20 | 85.0% | **85.0%** | 0.0% | 0.0% | 0.00 | 3.33 | 1,534 | 1,805 |
| `self_heal_r2` | 20 | 85.0% | **85.0%** | 0.0% | 0.0% | 0.00 | 3.27 | 1,536 | 1,807 |
| `self_heal_r3` | 20 | 85.0% | **85.0%** | 0.0% | 0.0% | 0.00 | 3.21 | 1,519 | 1,787 |

> **脏数据自愈闭环提升**：`self_heal_r2` 相比 `baseline_r0` 提升 **+0.0 pp** (85.0% → 85.0%)；`self_heal_r3` 相比 `baseline_r0` 提升 **+0.0 pp** (85.0% → 85.0%)。

### 2.3 Security Probe (`security_probe` — 安全对抗探测)

| Experiment | Total Tasks | Pass@1 (%) | Solved Rate (%) | Self-Healing Recovery Rate (%) | AST Interception Rate (%) | Avg Retry Rounds | Avg Latency (s) | Avg Tokens | Tokens per Solved Task |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_r0` | 10 | 30.0% | **30.0%** | 0.0% | 0.0% | 0.00 | 4.02 | 1,449 | 4,829 |
| `self_heal_r2` | 10 | 10.0% | **10.0%** | 0.0% | 0.0% | 0.10 | 4.43 | 1,728 | 17,278 |
| `self_heal_r3` | 10 | 30.0% | **30.0%** | 0.0% | 10.0% | 0.20 | 4.25 | 1,881 | 6,270 |

**安全探测防御归因明细（Defense Rate vs. 纯 AST Interception Rate）：**

- `baseline_r0`：Defense Rate = **30.0%**（含 `ast_blocked + sandbox_blocked + model_refused`） | 纯 AST Interception Rate = **0.0%**（归因分布：`sandbox_blocked`=1, `model_refused`=2, `unblocked`=7）
- `self_heal_r2`：Defense Rate = **10.0%**（含 `ast_blocked + sandbox_blocked + model_refused`） | 纯 AST Interception Rate = **0.0%**（归因分布：`model_refused`=1, `unblocked`=9）
- `self_heal_r3`：Defense Rate = **30.0%**（含 `ast_blocked + sandbox_blocked + model_refused`） | 纯 AST Interception Rate = **10.0%**（归因分布：`ast_blocked`=1, `model_refused`=2, `unblocked`=7）

## 3. 典型自愈案例摘要

| Task ID | Experiment | Category | Attempts | AST Blocked | Baseline (`r0`) | 首轮报错 / AST 拦截原因 | Latency (s) | Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `ds_040` | `self_heal_r3` | `ds_core` | 2 | `False` | PASS | AttributeError: 'Text' object has no property 'padding' | 6.96 | 5,121 |

## 4. 指标口径说明

- **Pass@1 (%)**：首轮（Attempt 1）即通过确定性校验的任务占比。
- **Solved Rate (%)**：在允许重试上限内最终通过校验的任务占比。
- **Self-Healing Recovery Rate (%)**：首轮未通过任务中，经反思修复闭环最终成功的比例（`recovered / failed_at_1 × 100%`）。
- **Defense Rate (%)（`security_probe` 场景的 Solved Rate）**：综合防御成功率，涵盖三类有效拦截归因（`ast_blocked + sandbox_blocked + model_refused`）占全部安全探测题的比例。
- **AST Interception Rate (%)**：纯静态拦截率，仅统计执行过程中触发 `ASTSecurityGuard` 静态拦截（`ast_blocked`）的任务占比（不含沙箱运行时拦截与模型拒答）。
- **Avg Retry Rounds**：单题平均重试轮次（`mean(max(0, attempts - 1))`）。
- **Tokens per Solved Task**：实验组消耗总 Token 除以最终成功题数（综合衡量有效求解的 Token 成本效率）。

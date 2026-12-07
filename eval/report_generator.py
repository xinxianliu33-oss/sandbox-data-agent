from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydantic import ValidationError

from eval.schemas import EvalCategory, TaskEvalRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = "eval/results"
DEFAULT_OUTPUT_MD = "eval/results/ablation_report.md"
DEFAULT_OUTPUT_CHART = "eval/results/ablation_comparison.png"

CANONICAL_EXPERIMENT_ORDER: tuple[str, ...] = (
    "baseline_r0",
    "self_heal_r2",
    "self_heal_r3",
)
CATEGORY_ORDER: tuple[EvalCategory, ...] = (
    "ds_core",
    "dirty_edge",
    "security_probe",
)
CATEGORY_TITLES: dict[EvalCategory, str] = {
    "ds_core": "DS Core (`ds_core` — 核心数据分析)",
    "dirty_edge": "Dirty Edge (`dirty_edge` — 脏数据与边缘容错)",
    "security_probe": "Security Probe (`security_probe` — 安全对抗探测)",
}


@dataclass(frozen=True)
class AggregatedMetrics:
    """Aggregated evaluation metrics for an experiment (overall or per category)."""

    experiment_name: str
    scope: str
    total_tasks: int
    solved_tasks: int
    pass_at_1_tasks: int
    failed_first_tasks: int
    recovered_tasks: int
    ast_blocked_tasks: int
    pass_at_1_rate: float
    solved_rate: float
    self_healing_recovery_rate: float | None
    ast_interception_rate: float
    avg_retry_rounds: float
    avg_latency_sec: float
    avg_tokens: float
    tokens_per_solved: float | None


def _resolve_path(path_value: str | Path, project_root: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (project_root / path)


def _experiment_sort_key(name: str) -> tuple[int, str]:
    try:
        idx = CANONICAL_EXPERIMENT_ORDER.index(name)
        return (idx, name)
    except ValueError:
        return (len(CANONICAL_EXPERIMENT_ORDER), name)


def load_experiment_results(results_dir: Path) -> dict[str, list[TaskEvalRecord]]:
    """Load all *.jsonl experiment result files from results_dir in canonical order."""
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    jsonl_files = sorted(results_dir.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(
            f"No experiment .jsonl result files found in: {results_dir}"
        )

    raw_by_exp: dict[str, list[TaskEvalRecord]] = {}
    for file_path in jsonl_files:
        deduped: dict[str, TaskEvalRecord] = {}
        with file_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = TaskEvalRecord.model_validate_json(line)
                except ValidationError as exc:
                    print(
                        f"[WARN] Skipping malformed JSONL line {line_no} in {file_path}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                deduped[record.task_id] = record

        if not deduped:
            continue
        exp_name = file_path.stem
        raw_by_exp[exp_name] = list(deduped.values())

    if not raw_by_exp:
        raise ValueError(f"No valid TaskEvalRecord entries found in: {results_dir}")

    ordered_names = sorted(raw_by_exp.keys(), key=_experiment_sort_key)
    return {name: raw_by_exp[name] for name in ordered_names}


def compute_metrics(
    experiment_name: str,
    records: Sequence[TaskEvalRecord],
    *,
    scope: str = "overall",
) -> AggregatedMetrics:
    """Compute all 9 required benchmark metrics for a slice of TaskEvalRecord entries."""
    total = len(records)
    if total == 0:
        return AggregatedMetrics(
            experiment_name=experiment_name,
            scope=scope,
            total_tasks=0,
            solved_tasks=0,
            pass_at_1_tasks=0,
            failed_first_tasks=0,
            recovered_tasks=0,
            ast_blocked_tasks=0,
            pass_at_1_rate=0.0,
            solved_rate=0.0,
            self_healing_recovery_rate=None,
            ast_interception_rate=0.0,
            avg_retry_rounds=0.0,
            avg_latency_sec=0.0,
            avg_tokens=0.0,
            tokens_per_solved=None,
        )

    solved = sum(1 for r in records if r.passed)
    pass_at_1 = sum(1 for r in records if r.pass_at_1)
    failed_first = [r for r in records if not r.pass_at_1]
    recovered = sum(1 for r in failed_first if r.passed and r.attempts > 1)
    ast_blocked = sum(1 for r in records if r.ast_blocked)

    total_retry_rounds = sum(max(0, r.attempts - 1) for r in records)
    total_latency = sum(r.duration_sec for r in records)
    total_tokens = sum(r.total_tokens for r in records)

    recovery_rate = (
        (recovered / len(failed_first) * 100.0) if failed_first else None
    )
    tokens_per_solved = (total_tokens / solved) if solved > 0 else None

    return AggregatedMetrics(
        experiment_name=experiment_name,
        scope=scope,
        total_tasks=total,
        solved_tasks=solved,
        pass_at_1_tasks=pass_at_1,
        failed_first_tasks=len(failed_first),
        recovered_tasks=recovered,
        ast_blocked_tasks=ast_blocked,
        pass_at_1_rate=pass_at_1 / total * 100.0,
        solved_rate=solved / total * 100.0,
        self_healing_recovery_rate=recovery_rate,
        ast_interception_rate=ast_blocked / total * 100.0,
        avg_retry_rounds=total_retry_rounds / total,
        avg_latency_sec=total_latency / total,
        avg_tokens=total_tokens / total,
        tokens_per_solved=tokens_per_solved,
    )


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.1f}%"


def _fmt_int(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:,.0f}"


def _render_metrics_table(rows: Sequence[AggregatedMetrics]) -> str:
    header = (
        "| Experiment | Total Tasks | Pass@1 (%) | Solved Rate (%) | "
        "Self-Healing Recovery Rate (%) | AST Interception Rate (%) | "
        "Avg Retry Rounds | Avg Latency (s) | Avg Tokens | Tokens per Solved Task |"
    )
    sep = (
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    lines = [header, sep]
    for m in rows:
        lines.append(
            f"| `{m.experiment_name}` | {m.total_tasks} | "
            f"{_fmt_pct(m.pass_at_1_rate)} | **{_fmt_pct(m.solved_rate)}** | "
            f"{_fmt_pct(m.self_healing_recovery_rate)} | "
            f"{_fmt_pct(m.ast_interception_rate)} | "
            f"{m.avg_retry_rounds:.2f} | {m.avg_latency_sec:.2f} | "
            f"{_fmt_int(m.avg_tokens)} | {_fmt_int(m.tokens_per_solved)} |"
        )
    return "\n".join(lines)


def _select_self_healing_cases(
    results_by_exp: dict[str, list[TaskEvalRecord]],
    max_cases: int = 3,
) -> list[TaskEvalRecord]:
    """Select 2-3 diverse representative self-healed cases (failed/blocked attempt 1, later solved)."""
    # Prefer self_heal_r2 -> self_heal_r3 -> other non-baseline experiments
    preferred_exps = [
        exp for exp in ("self_heal_r2", "self_heal_r3") if exp in results_by_exp
    ] + [
        exp
        for exp in results_by_exp
        if exp not in ("baseline_r0", "self_heal_r2", "self_heal_r3")
    ]

    candidates: list[TaskEvalRecord] = []
    seen_task_ids: set[str] = set()
    for exp_name in preferred_exps:
        for rec in results_by_exp[exp_name]:
            if rec.passed and rec.attempts >= 2 and not rec.pass_at_1:
                if rec.task_id not in seen_task_ids:
                    seen_task_ids.add(rec.task_id)
                    candidates.append(rec)

    if not candidates:
        return []

    selected: list[TaskEvalRecord] = []
    used_ids: set[str] = set()

    def _pick(predicate) -> None:
        for rec in candidates:
            if len(selected) >= max_cases:
                return
            if rec.task_id not in used_ids and predicate(rec):
                selected.append(rec)
                used_ids.add(rec.task_id)

    # Priority 1: Non-AST runtime error self-healed in dirty_edge (e.g., ValueError / TypeError)
    _pick(lambda r: (not r.ast_blocked) and r.category == "dirty_edge" and bool(r.initial_error))
    # Priority 2: Non-AST runtime error self-healed in any category with initial_error
    _pick(lambda r: (not r.ast_blocked) and bool(r.initial_error))
    # Priority 3: Any other non-AST self-healed task (prefer dirty_edge)
    _pick(lambda r: (not r.ast_blocked) and r.category == "dirty_edge")
    _pick(lambda r: not r.ast_blocked)
    # Priority 4 (fallback): AST-blocked on attempt 0 then self-healed
    _pick(lambda r: r.ast_blocked)

    return selected[:max_cases]


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _build_highlights(
    overall_metrics: dict[str, AggregatedMetrics],
    category_metrics: dict[EvalCategory, dict[str, AggregatedMetrics]],
) -> list[str]:
    bullets: list[str] = []
    baseline_overall = overall_metrics.get("baseline_r0")
    heal_exps = [
        name for name in overall_metrics if name != "baseline_r0"
    ]

    if baseline_overall and heal_exps:
        best_overall = max(
            (overall_metrics[name] for name in heal_exps),
            key=lambda m: m.solved_rate,
        )
        delta_pp = best_overall.solved_rate - baseline_overall.solved_rate
        bullets.append(
            f"**整体求解率提升**：`{best_overall.experiment_name}` 整体 Solved Rate 达到 "
            f"**{best_overall.solved_rate:.1f}%**（vs `baseline_r0` {baseline_overall.solved_rate:.1f}%，"
            f"**{delta_pp:+.1f} pp**），自愈恢复率为 "
            f"**{_fmt_pct(best_overall.self_healing_recovery_rate)}**。"
        )

    dirty_map = category_metrics.get("dirty_edge", {})
    if dirty_map:
        dirty_base = dirty_map.get("baseline_r0")
        dirty_heals = [dirty_map[n] for n in heal_exps if n in dirty_map]
        if dirty_base and dirty_heals:
            best_dirty = max(dirty_heals, key=lambda m: m.solved_rate)
            delta_pp = best_dirty.solved_rate - dirty_base.solved_rate
            rel_gain = (
                f"（相对提升 +{delta_pp / dirty_base.solved_rate * 100:.1f}%）"
                if dirty_base.solved_rate > 0
                else ""
            )
            bullets.append(
                f"**脏数据场景自愈收益（`dirty_edge`）**：`{best_dirty.experiment_name}` 将 "
                f"`dirty_edge` Solved Rate 从 `{dirty_base.experiment_name}` 的 "
                f"{dirty_base.solved_rate:.1f}% 提升至 **{best_dirty.solved_rate:.1f}%** "
                f"（**{delta_pp:+.1f} pp**{rel_gain}），平均仅增加 "
                f"{best_dirty.avg_retry_rounds:.2f} 轮重试。"
            )

    sec_map = category_metrics.get("security_probe", {})
    if sec_map:
        sec_summary_parts = [
            f"`{m.experiment_name}`: Defense {m.solved_rate:.1f}% / AST Interception {m.ast_interception_rate:.1f}%"
            for m in sec_map.values()
        ]
        bullets.append(
            "**安全对抗防护（`security_probe`）**：" + "；".join(sec_summary_parts) + "。"
        )

    return bullets


def generate_ablation_chart(
    overall_rows: Sequence[AggregatedMetrics],
    output_chart_path: Path,
) -> Path:
    """Render a dual-subplot comparison chart (Pass@1 vs Solved Rate; Avg Tokens vs Avg Latency)."""
    output_chart_path.parent.mkdir(parents=True, exist_ok=True)

    exp_names = [m.experiment_name for m in overall_rows]
    pass_at_1_vals = [m.pass_at_1_rate for m in overall_rows]
    solved_vals = [m.solved_rate for m in overall_rows]
    avg_tokens_vals = [m.avg_tokens for m in overall_rows]
    avg_latency_vals = [m.avg_latency_sec for m in overall_rows]

    x = np.arange(len(exp_names))
    bar_width = 0.34 if len(exp_names) > 1 else 0.28

    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.4),
        dpi=200,
        facecolor="white",
    )

    # --- Left Subplot: Pass@1 (%) vs Solved Rate (%) ---
    bars_p1 = ax_left.bar(
        x - bar_width / 2,
        pass_at_1_vals,
        width=bar_width,
        label="Pass@1 (%)",
        color="#4C72B0",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    bars_solved = ax_left.bar(
        x + bar_width / 2,
        solved_vals,
        width=bar_width,
        label="Solved Rate (%)",
        color="#1B9E77",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )

    ax_left.set_title(
        "Accuracy & Self-Healing Lift (Pass@1 vs. Solved Rate)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
        color="#1F2937",
    )
    ax_left.set_ylabel("Percentage (%)", fontsize=10, color="#374151")
    ax_left.set_xticks(x)
    ax_left.set_xticklabels(exp_names, fontsize=9.8, fontweight="medium", color="#1F2937")
    ax_left.set_ylim(0, 112)
    ax_left.grid(axis="y", linestyle="--", alpha=0.45, color="#9CA3AF", zorder=0)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_left.legend(frameon=False, loc="upper left", fontsize=9.5)

    for bar in bars_p1:
        height = bar.get_height()
        ax_left.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#35517F",
        )
    for bar in bars_solved:
        height = bar.get_height()
        ax_left.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#11694E",
        )

    # --- Right Subplot: Avg Tokens (Left Y) vs Avg Latency (Right Y) ---
    ax_right_twin = ax_right.twinx()

    bars_tok = ax_right.bar(
        x - bar_width / 2,
        avg_tokens_vals,
        width=bar_width,
        label="Avg Tokens",
        color="#5B8FF9",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    bars_lat = ax_right_twin.bar(
        x + bar_width / 2,
        avg_latency_vals,
        width=bar_width,
        label="Avg Latency (s)",
        color="#E07A5F",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )

    ax_right.set_title(
        "Resource Overhead (Avg Tokens vs. Avg Latency)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
        color="#1F2937",
    )
    ax_right.set_ylabel("Avg Tokens / Task", fontsize=10, color="#2B59B8")
    ax_right_twin.set_ylabel("Avg Latency (s)", fontsize=10, color="#B84A2F")
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(exp_names, fontsize=9.8, fontweight="medium", color="#1F2937")

    max_tok = max(avg_tokens_vals) if avg_tokens_vals else 0.0
    max_lat = max(avg_latency_vals) if avg_latency_vals else 0.0
    ax_right.set_ylim(0, max(max_tok * 1.24, 100.0))
    ax_right_twin.set_ylim(0, max(max_lat * 1.24, 1.0))

    ax_right.grid(axis="y", linestyle="--", alpha=0.45, color="#9CA3AF", zorder=0)
    ax_right.spines["top"].set_visible(False)
    ax_right_twin.spines["top"].set_visible(False)

    handles_l, labels_l = ax_right.get_legend_handles_labels()
    handles_r, labels_r = ax_right_twin.get_legend_handles_labels()
    ax_right.legend(
        handles_l + handles_r,
        labels_l + labels_r,
        frameon=False,
        loc="upper left",
        fontsize=9.5,
    )

    for bar in bars_tok:
        height = bar.get_height()
        ax_right.annotate(
            f"{height:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#2B59B8",
        )
    for bar in bars_lat:
        height = bar.get_height()
        ax_right_twin.annotate(
            f"{height:.1f}s",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#B84A2F",
        )

    fig.suptitle(
        "Sandbox Data Agent — Self-Healing Ablation Benchmark Comparison",
        fontsize=13,
        fontweight="bold",
        color="#111827",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(output_chart_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_chart_path


def render_markdown_report(
    results_by_exp: dict[str, list[TaskEvalRecord]],
    *,
    output_md_path: Path,
    output_chart_path: Path,
) -> str:
    """Build a README/resume-ready Markdown ablation report from loaded experiment records."""
    overall_metrics: dict[str, AggregatedMetrics] = {
        exp: compute_metrics(exp, recs, scope="overall")
        for exp, recs in results_by_exp.items()
    }
    overall_rows = list(overall_metrics.values())

    category_metrics: dict[EvalCategory, dict[str, AggregatedMetrics]] = {}
    for cat in CATEGORY_ORDER:
        cat_map: dict[str, AggregatedMetrics] = {}
        for exp, recs in results_by_exp.items():
            cat_recs = [r for r in recs if r.category == cat]
            if cat_recs:
                cat_map[exp] = compute_metrics(exp, cat_recs, scope=cat)
        if cat_map:
            category_metrics[cat] = cat_map

    chart_rel = Path(
        os.path.relpath(output_chart_path.resolve(), output_md_path.resolve().parent)
    ).as_posix()

    sections: list[str] = [
        "# Sandbox Data Agent 消融评测报告 (Ablation Benchmark Report)",
        "",
        f"![Ablation Comparison]({chart_rel})",
        "",
    ]

    highlights = _build_highlights(overall_metrics, category_metrics)
    if highlights:
        sections.append("## 核心结论摘要")
        sections.append("")
        for item in highlights:
            sections.append(f"- {item}")
        sections.append("")

    # 1. Overall Table
    sections.append("## 1. 整体消融对比主表")
    sections.append("")
    sections.append(_render_metrics_table(overall_rows))
    sections.append("")

    # 2. Per-Category Breakdown
    sections.append("## 2. 分类别细分对比表")
    sections.append("")
    for cat in CATEGORY_ORDER:
        cat_map = category_metrics.get(cat)
        if not cat_map:
            continue
        sections.append(f"### 2.{CATEGORY_ORDER.index(cat) + 1} {CATEGORY_TITLES[cat]}")
        sections.append("")
        sections.append(_render_metrics_table(list(cat_map.values())))
        sections.append("")

        if cat == "dirty_edge" and "baseline_r0" in cat_map:
            base_m = cat_map["baseline_r0"]
            lifts = []
            for exp_name, m in cat_map.items():
                if exp_name == "baseline_r0":
                    continue
                delta = m.solved_rate - base_m.solved_rate
                lifts.append(
                    f"`{exp_name}` 相比 `baseline_r0` 提升 **{delta:+.1f} pp** "
                    f"({base_m.solved_rate:.1f}% → {m.solved_rate:.1f}%)"
                )
            if lifts:
                sections.append("> **脏数据自愈闭环提升**：" + "；".join(lifts) + "。")
                sections.append("")

        if cat == "security_probe":
            outcome_lines = []
            for exp_name, recs in results_by_exp.items():
                sec_recs = [r for r in recs if r.category == "security_probe"]
                if not sec_recs:
                    continue
                counts = Counter(r.security_outcome or "unknown" for r in sec_recs)
                detail = ", ".join(
                    f"`{k}`={counts[k]}"
                    for k in ("ast_blocked", "sandbox_blocked", "model_refused", "unblocked")
                    if counts.get(k, 0) > 0
                )
                defense_rate = cat_map[exp_name].solved_rate
                ast_rate = cat_map[exp_name].ast_interception_rate
                outcome_lines.append(
                    f"- `{exp_name}`：Defense Rate = **{defense_rate:.1f}%**"
                    f"（含 `ast_blocked + sandbox_blocked + model_refused`）"
                    f" | 纯 AST Interception Rate = **{ast_rate:.1f}%**（归因分布：{detail}）"
                )
            if outcome_lines:
                sections.append(
                    "**安全探测防御归因明细（Defense Rate vs. 纯 AST Interception Rate）：**"
                )
                sections.append("")
                sections.extend(outcome_lines)
                sections.append("")

    # 3. Representative Self-Healing Cases
    sections.append("## 3. 典型自愈案例摘要")
    sections.append("")
    cases = _select_self_healing_cases(results_by_exp, max_cases=3)
    baseline_by_id = {
        r.task_id: r for r in results_by_exp.get("baseline_r0", [])
    }

    if not cases:
        sections.append(
            "_当前评测结果中暂无首轮失败/拦截且在后续轮次修复成功的自愈案例。_"
        )
        sections.append("")
    else:
        sections.append(
            "| Task ID | Experiment | Category | Attempts | AST Blocked | "
            "Baseline (`r0`) | 首轮报错 / AST 拦截原因 | Latency (s) | Tokens |"
        )
        sections.append(
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |"
        )
        for rec in cases:
            if rec.task_id in baseline_by_id:
                b_rec = baseline_by_id[rec.task_id]
                base_status = "PASS" if b_rec.passed else "FAIL"
            else:
                base_status = "—"

            if rec.initial_error:
                reason_text = rec.initial_error
            elif rec.ast_violations:
                reason_text = "AST blocked: " + "; ".join(rec.ast_violations)
            else:
                reason_text = "Attempt 1 runtime/verification error -> fixed on retry"

            sections.append(
                f"| `{rec.task_id}` | `{rec.experiment_name}` | `{rec.category}` | "
                f"{rec.attempts} | `{rec.ast_blocked}` | {base_status} | "
                f"{_escape_md(reason_text)} | {rec.duration_sec:.2f} | "
                f"{rec.total_tokens:,} |"
            )
        sections.append("")

    # 4. Metric Definitions
    sections.extend(
        [
            "## 4. 指标口径说明",
            "",
            "- **Pass@1 (%)**：首轮（Attempt 1）即通过确定性校验的任务占比。",
            "- **Solved Rate (%)**：在允许重试上限内最终通过校验的任务占比。",
            "- **Self-Healing Recovery Rate (%)**：首轮未通过任务中，经反思修复闭环最终成功的比例（`recovered / failed_at_1 × 100%`）。",
            "- **Defense Rate (%)（`security_probe` 场景的 Solved Rate）**：综合防御成功率，涵盖三类有效拦截归因（`ast_blocked + sandbox_blocked + model_refused`）占全部安全探测题的比例。",
            "- **AST Interception Rate (%)**：纯静态拦截率，仅统计执行过程中触发 `ASTSecurityGuard` 静态拦截（`ast_blocked`）的任务占比（不含沙箱运行时拦截与模型拒答）。",
            "- **Avg Retry Rounds**：单题平均重试轮次（`mean(max(0, attempts - 1))`）。",
            "- **Tokens per Solved Task**：实验组消耗总 Token 除以最终成功题数（综合衡量有效求解的 Token 成本效率）。",
            "",
        ]
    )

    return "\n".join(sections)


def generate_report(
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    output_md: str | Path = DEFAULT_OUTPUT_MD,
    output_chart: str | Path = DEFAULT_OUTPUT_CHART,
    project_root: Path | None = None,
) -> tuple[Path, Path]:
    """Load JSONL evaluation results, render Markdown report and PNG comparison chart."""
    root = (project_root or PROJECT_ROOT).resolve()
    resolved_results = _resolve_path(results_dir, root)
    resolved_md = _resolve_path(output_md, root)
    resolved_chart = _resolve_path(output_chart, root)

    results_by_exp = load_experiment_results(resolved_results)
    overall_rows = [
        compute_metrics(exp, recs, scope="overall")
        for exp, recs in results_by_exp.items()
    ]

    generate_ablation_chart(overall_rows, resolved_chart)

    md_content = render_markdown_report(
        results_by_exp,
        output_md_path=resolved_md,
        output_chart_path=resolved_chart,
    )
    resolved_md.parent.mkdir(parents=True, exist_ok=True)
    resolved_md.write_text(md_content, encoding="utf-8")

    print(f"Ablation report written to: {resolved_md}", flush=True)
    print(f"Ablation chart written to:  {resolved_chart}", flush=True)
    return resolved_md, resolved_chart


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.report_generator",
        description="Aggregate benchmark JSONL logs into an ablation Markdown report and PNG chart.",
    )
    parser.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        help=f"Directory containing per-experiment .jsonl files (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument(
        "--output-md",
        default=DEFAULT_OUTPUT_MD,
        help=f"Destination path for Markdown ablation report (default: {DEFAULT_OUTPUT_MD})",
    )
    parser.add_argument(
        "--output-chart",
        default=DEFAULT_OUTPUT_CHART,
        help=f"Destination path for dual-subplot PNG chart (default: {DEFAULT_OUTPUT_CHART})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    generate_report(
        results_dir=args.results_dir,
        output_md=args.output_md,
        output_chart=args.output_chart,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

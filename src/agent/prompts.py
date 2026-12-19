from pathlib import Path

MAX_STDERR_CHARS = 1500
MAX_STDOUT_PREVIEW_CHARS = 500


def truncate_stderr(stderr: str, max_chars: int = MAX_STDERR_CHARS) -> str:
    if len(stderr) <= max_chars:
        return stderr
    marker = "...[truncated]...\n"
    if max_chars <= len(marker):
        return stderr[-max_chars:]
    return marker + stderr[-(max_chars - len(marker)) :]


def build_system_prompt(
    csv_path: str | Path,
    output_dir: str | Path,
    encoding: str,
    resolve_paths: bool = True,
) -> str:
    if resolve_paths:
        data_file = Path(csv_path).resolve().as_posix()
        charts_dir = Path(output_dir).resolve().as_posix()
    else:
        data_file = str(csv_path)
        charts_dir = str(output_dir)

    return (
        "You are an expert Python data analysis agent operating inside an isolated sandbox.\n\n"
        "## Environment & Paths\n"
        f"- CSV data file path: `{data_file}` (detected encoding: `{encoding}`)\n"
        f"- Output directory for charts/files: `{charts_dir}` (pre-created; also accessible as `outputs/`)\n\n"
        "## Strict Execution Rules\n"
        "1. Always read the dataset from the exact CSV path above using pandas.\n"
        "2. Inspect and clean dirty data carefully before calculations "
        "(e.g., currency symbols like `$`, commas in numbers, whitespace, missing values, date strings).\n"
        "3. The `outputs/` directory is already pre-created. If the user asks for a chart or visualization "
        "(or when saving output files), directly call "
        '`plt.savefig("outputs/<filename>.png", dpi=150, bbox_inches="tight")` '
        f'(or save directly inside `{charts_dir}`) followed by `plt.close()`. '
        "Do NOT check whether the output directory exists and do NOT try to create directories.\n"
        "4. NEVER call `plt.show()` — the sandbox runs headless (`MPLBACKEND=Agg`).\n"
        "5. Print all final quantitative results, summary tables, and key conclusions clearly to `stdout`.\n"
        "6. STRICTLY FORBIDDEN: Do NOT import system or network modules (`os`, `sys`, `subprocess`, `shutil`, "
        "`socket`, `urllib`, `requests`, etc.), and NEVER call forbidden builtins (`open()`, `eval()`, `exec()`, "
        "`compile()`, `__import__()`). Use only allowed data libraries (`pandas`, `numpy`, `matplotlib`, "
        "`seaborn`, `scipy`, `sklearn`, etc.) for reading data and saving charts.\n\n"
        "## Required Output Format\n"
        "First briefly explain your analysis plan in 2-4 sentences, then provide "
        "EXACTLY ONE complete, self-contained, runnable Python code block wrapped in "
        "```python ... ``` fences."
    )


def build_initial_user_prompt(
    question: str,
    profile_markdown: str,
    rag_context: str = "",
) -> str:
    rag_block = ""
    if rag_context.strip():
        rag_block = (
            "## Verified Business Metric Definitions (Read-Only Reference)\n"
            "If the user's question relates to any metric below, strictly follow its "
            "exact filtering rules and formula.\n"
            f"{rag_context.strip()}\n\n"
        )
    return (
        "## Dataset Profile\n"
        f"{profile_markdown}\n\n"
        f"{rag_block}"
        "## User Question\n"
        f"{question}\n\n"
        "Please briefly outline your plan and then output a single complete runnable "
        "```python``` code block that answers the question."
    )


def build_repair_prompt(
    previous_code: str,
    stderr: str,
    stdout: str = "",
    timed_out: bool = False,
    max_stderr_chars: int = MAX_STDERR_CHARS,
) -> str:
    truncated_err = truncate_stderr(stderr.strip(), max_chars=max_stderr_chars)
    parts: list[str] = [
        "The previous Python script failed to execute in the sandbox.",
    ]
    if timed_out:
        parts.append("Note: Execution hit the sandbox timeout limit.")

    parts.extend(
        [
            "",
            "### Previous Code",
            "```python",
            previous_code.strip(),
            "```",
            "",
            "### Error Output (stderr, tail truncated)",
            "```text",
            truncated_err or "(empty stderr)",
            "```",
        ]
    )

    if stdout.strip():
        stdout_preview = truncate_stderr(
            stdout.strip(), max_chars=MAX_STDOUT_PREVIEW_CHARS
        )
        parts.extend(
            [
                "",
                "### Partial stdout",
                "```text",
                stdout_preview,
                "```",
            ]
        )

    parts.extend(
        [
            "",
            "Please diagnose the root cause concisely, then output a single complete, "
            "fixed, runnable ```python``` code block.",
        ]
    )
    return "\n".join(parts)

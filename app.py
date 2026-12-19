import mimetypes
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.agent.orchestrator import DataAnalysisOrchestrator
from src.agent.profiler import DatasetProfile, profile_csv
from src.agent.prompts import truncate_stderr
from src.agent.state import AgentState, RunResult, StepRecord
from src.config import settings
from src.llm.client import LLMClient
from src.sandbox.base import BaseRunner
from src.sandbox.docker_runner import DockerSandboxRunner
from src.sandbox.local_runner import LocalSubprocessRunner

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_sales.csv"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
RUNNER_LOCAL_LABEL = "Local Subprocess"
RUNNER_DOCKER_LABEL = "Docker Isolated Sandbox"
DEFAULT_QUESTION = (
    "请先清洗 unit_price 中的货币符号与缺失值，按 region 统计总销售额和总销量，"
    "将清晰统计结果打印出来，并绘制各地区总销售额柱状图保存。"
)


@st.cache_data(show_spinner=False)
def _profile_file_cached(path_str: str, mtime_ns: int) -> DatasetProfile:
    _ = mtime_ns
    return profile_csv(Path(path_str))


@st.cache_data(show_spinner=False)
def _profile_bytes_cached(filename: str, raw_bytes: bytes) -> DatasetProfile:
    safe_name = Path(filename).name
    if not safe_name.lower().endswith(".csv"):
        safe_name = f"{safe_name}.csv"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        tmp_path.write_bytes(raw_bytes)
        profile = profile_csv(tmp_path)
    return profile.model_copy(update={"file_path": safe_name})


def _render_step_event(step: StepRecord) -> None:
    if step.state == AgentState.PROFILING:
        st.caption(
            f"✅ **[PROFILING]** {step.thought} · `{step.latency_ms:.0f} ms`"
        )
    elif step.state == AgentState.CODE_GEN:
        label = (
            f"💡 Attempt {step.attempt} · 代码生成 (CODE_GEN) | "
            f"{step.tokens_used} tokens · {step.latency_ms:.0f} ms"
        )
        with st.expander(label, expanded=False):
            if step.thought:
                st.markdown("**模型思考摘要**")
                st.markdown(step.thought)
            if step.code:
                st.markdown("**生成代码**")
                st.code(step.code, language="python")
            else:
                st.warning("未从模型回复中提取到可执行 Python 代码块。")
    elif step.state == AgentState.AST_CHECK:
        if step.ast_blocked or step.ast_violations:
            status_tag = (
                f"拦截 ({len(step.ast_violations)} 项违规)"
                if step.ast_blocked
                else f"语法错误 ({len(step.ast_violations)} 项)"
            )
            label = (
                f"🛡️ Attempt {step.attempt} · AST 静态安全检查 (AST_CHECK) | "
                f"{status_tag} · {step.latency_ms:.2f} ms"
            )
            with st.expander(label, expanded=False):
                st.error(
                    "静态 AST 安全门卫拦截了本次代码执行（未进入沙箱进程），"
                    "违规明细已转为反思上下文反馈给模型修复："
                )
                for violation in step.ast_violations:
                    st.markdown(f"- `{violation}`")
        else:
            st.caption(
                f"🛡️ **[AST_CHECK]** Attempt {step.attempt} 静态安检通过（0 违规）· `{step.latency_ms:.2f} ms`"
            )
    elif step.state == AgentState.SANDBOX_RUN and step.exec_result is not None:
        res = step.exec_result
        if res.success:
            status_tag = "成功 (returncode=0)"
        elif res.timed_out:
            status_tag = "超时 (timed_out=True)"
        else:
            status_tag = f"失败 (returncode={res.returncode})"

        label = (
            f"🧪 Attempt {step.attempt} · 沙箱执行 (SANDBOX_RUN) | "
            f"{status_tag} · {res.duration_ms:.0f} ms"
        )
        with st.expander(label, expanded=not res.success):
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("退出码", res.returncode)
            col_b.metric("执行耗时", f"{res.duration_ms:.0f} ms")
            col_c.metric("新产物数", len(res.output_files))

            if res.stdout.strip():
                st.markdown("**stdout 输出**")
                st.code(res.stdout.strip(), language="text")

            if not res.success:
                err_text = truncate_stderr(res.stderr.strip()) or "未知执行错误"
                st.error(f"沙箱执行错误（截断后 stderr）：\n\n{err_text}")
    elif step.state == AgentState.REFLECTING:
        retry_index = step.attempt + 1
        st.warning(
            f"🔄 **[REFLECTING]** 第 {step.attempt} 轮执行失败，"
            f"正在触发第 {retry_index} 次自愈重试，将报错上下文反馈给模型修复..."
        )
    elif step.state == AgentState.FINISHED:
        st.success(f"🎉 **[FINISHED]** 在第 {step.attempt} 轮执行成功并完成分析。")
    elif step.state == AgentState.FAILED:
        st.error(f"❌ **[FAILED]** 已达到重试上限或发生不可恢复错误（Attempt {step.attempt}）。")


def _render_result_delivery(result: RunResult, run_dir: Path | None) -> None:
    st.subheader("结果交付")

    col1, col2, col3 = st.columns(3)
    state_label = (
        "✅ FINISHED"
        if result.final_state == AgentState.FINISHED
        else "❌ FAILED"
    )
    col1.metric("最终状态", state_label)
    col2.metric("总耗时", f"{result.total_latency_ms / 1000:.2f} s")
    col3.metric("总 Token 消耗", f"{result.total_tokens:,}")

    if run_dir is not None:
        st.caption(f"本次任务目录：`{run_dir}` · 重试次数：{max(0, len(result.steps) - 1)}")

    if result.error_message:
        st.error(f"任务执行失败：\n\n{result.error_message}")

    st.markdown("#### 分析结论（stdout）")
    if result.final_stdout.strip():
        st.code(result.final_stdout.strip(), language="text")
    else:
        st.info("本次运行无标准输出内容。")

    if result.output_files:
        st.markdown("#### 生成产物与图表")
        for idx, file_str in enumerate(result.output_files):
            file_path = Path(file_str)
            if not file_path.exists():
                st.warning(f"产物文件不存在：`{file_path}`")
                continue

            suffix = file_path.suffix.lower()
            mime_type, _ = mimetypes.guess_type(file_path.name)
            file_bytes = file_path.read_bytes()

            if suffix in IMAGE_EXTENSIONS:
                st.image(file_bytes, caption=file_path.name, width="stretch")

            st.download_button(
                label=f"⬇️ 下载 {file_path.name}",
                data=file_bytes,
                file_name=file_path.name,
                mime=mime_type or "application/octet-stream",
                key=f"download_artifact_{idx}_{file_path.name}",
            )


def main() -> None:
    st.set_page_config(
        page_title="Sandbox Data Analysis Agent",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 沙箱数据分析与计算 Agent")
    st.caption("纯 Python 自愈状态机驱动 · 隔离沙箱执行 · 自动纠错与可视化交付")

    # 1. 左侧边栏
    with st.sidebar:
        st.header("数据与参数配置")
        uploaded_file = st.file_uploader(
            "上传 CSV 文件",
            type=["csv"],
            help="上传自定义 CSV 后将优先使用上传文件进行分析。",
        )
        use_sample = st.checkbox(
            "使用内置示例数据（data/sample_sales.csv）",
            value=True,
        )

        st.divider()
        default_retries = min(max(int(settings.max_retries), 0), 5)
        default_timeout = min(max(int(settings.sandbox_timeout), 10), 60)

        max_retries = st.slider(
            "最大自愈重试次数 (max_retries)",
            min_value=0,
            max_value=5,
            value=default_retries,
            step=1,
        )
        sandbox_timeout = st.slider(
            "沙箱超时时间 (sandbox_timeout / 秒)",
            min_value=10,
            max_value=60,
            value=default_timeout,
            step=5,
        )

        st.divider()
        runner_choice = st.radio(
            "运行沙箱环境",
            options=[RUNNER_LOCAL_LABEL, RUNNER_DOCKER_LABEL],
            index=0,
            help="默认使用本地子进程；切换为 Docker 后将在无网络、只读根目录与资源受限容器中执行代码。",
        )
        docker_ready = True
        docker_error = ""
        if runner_choice == RUNNER_DOCKER_LABEL:
            probe_runner = DockerSandboxRunner(
                workspace_root=PROJECT_ROOT,
                timeout=sandbox_timeout,
            )
            docker_ready, docker_error = probe_runner.check_availability()
            if docker_ready:
                st.success("Docker 隔离沙箱已就绪")
            else:
                st.warning(f"Docker 沙箱当前不可用：\n\n{docker_error}")

    # 确定当前数据源
    source_mode: str | None = None
    data_label = ""
    uploaded_bytes: bytes | None = None

    if uploaded_file is not None:
        source_mode = "upload"
        data_label = uploaded_file.name
        uploaded_bytes = uploaded_file.getvalue()
        st.sidebar.success(f"当前数据源：上传文件 `{data_label}`")
    elif use_sample:
        if SAMPLE_CSV_PATH.exists():
            source_mode = "sample"
            data_label = "data/sample_sales.csv"
            st.sidebar.info(f"当前数据源：内置示例 `{data_label}`")
        else:
            st.error(f"未找到内置示例数据：`{SAMPLE_CSV_PATH}`")
            return
    else:
        st.info("请在左侧边栏上传一个 CSV 文件，或勾选“使用内置示例数据（data/sample_sales.csv）”。")
        return

    # 2. 主页面数据预览区
    st.subheader("1. 数据概览与预览")
    try:
        if source_mode == "upload" and uploaded_bytes is not None:
            profile = _profile_bytes_cached(data_label, uploaded_bytes)
        else:
            stat = SAMPLE_CSV_PATH.stat()
            profile = _profile_file_cached(str(SAMPLE_CSV_PATH), stat.st_mtime_ns)
    except Exception as exc:
        st.error(f"CSV 数据探查失败：{exc}")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("当前数据", data_label)
    m2.metric("总行数", f"{profile.row_count:,}")
    m3.metric("总列数", profile.col_count)
    m4.metric("检测编码", profile.encoding)

    with st.expander("展开查看前 5 行数据预览与字段信息", expanded=False):
        if profile.sample_rows:
            st.dataframe(pd.DataFrame(profile.sample_rows), width="stretch")
        else:
            st.info("该 CSV 无样本行。")

        col_summary_rows = [
            {
                "列名": col.name,
                "类型": col.dtype,
                "缺失数": col.missing_count,
                "缺失率": f"{col.missing_rate:.1%}",
                "非空唯一值": col.unique_count,
                "摘要": col.summary_text(),
            }
            for col in profile.columns
        ]
        if col_summary_rows:
            st.markdown("**列画像摘要**")
            st.dataframe(pd.DataFrame(col_summary_rows), width="stretch")

    # 3. 问题输入与实时执行流
    st.subheader("2. 提问与实时执行")
    question = st.text_area(
        "输入你的数据分析问题",
        value=DEFAULT_QUESTION,
        height=90,
        placeholder="例如：清洗异常价格后统计各品类平均客单价并画图...",
    )
    run_clicked = st.button("🚀 开始分析", type="primary")

    if run_clicked:
        if not question.strip():
            st.warning("请先输入数据分析问题。")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        run_dir = (PROJECT_ROOT / "runs" / timestamp).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

        if source_mode == "upload" and uploaded_bytes is not None:
            safe_csv_name = Path(data_label).name
            if not safe_csv_name.lower().endswith(".csv"):
                safe_csv_name = f"{safe_csv_name}.csv"
            target_csv_path = run_dir / safe_csv_name
            target_csv_path.write_bytes(uploaded_bytes)
        else:
            target_csv_path = SAMPLE_CSV_PATH

        runner: BaseRunner
        if runner_choice == RUNNER_DOCKER_LABEL:
            if not docker_ready:
                st.error(
                    "无法启动 Docker 隔离沙箱，请先启动 Docker Desktop 并确保镜像已构建，"
                    "或在左侧边栏切换回 Local Subprocess 模式。\n\n"
                    f"详细信息：{docker_error}"
                )
                return
            runner = DockerSandboxRunner(
                workspace_root=PROJECT_ROOT,
                timeout=sandbox_timeout,
            )
        else:
            runner = LocalSubprocessRunner()

        orchestrator = DataAnalysisOrchestrator(
            llm_client=LLMClient(),
            runner=runner,
            max_retries=max_retries,
            sandbox_timeout=sandbox_timeout,
        )

        step_events: list[StepRecord] = []

        try:
            with st.status("正在执行数据分析任务...", expanded=True) as status_box:

                def _on_step(step: StepRecord) -> None:
                    step_events.append(step)
                    if step.state == AgentState.PROFILING:
                        status_box.update(label="数据探查完成，正在生成分析代码...", state="running")
                    elif step.state == AgentState.CODE_GEN:
                        status_box.update(
                            label=f"Attempt {step.attempt}：代码已生成，正在进行 AST 静态安全检查...",
                            state="running",
                        )
                    elif step.state == AgentState.AST_CHECK:
                        if step.ast_blocked or step.ast_violations:
                            status_box.update(
                                label=f"Attempt {step.attempt}：AST 静态安全检查拦截了违规代码...",
                                state="running",
                            )
                        else:
                            status_box.update(
                                label=f"Attempt {step.attempt}：AST 静态安全检查通过，进入沙箱执行...",
                                state="running",
                            )
                    elif step.state == AgentState.SANDBOX_RUN:
                        status_box.update(
                            label=f"Attempt {step.attempt}：沙箱执行已结束，正在检查结果...",
                            state="running",
                        )
                    elif step.state == AgentState.REFLECTING:
                        status_box.update(
                            label=f"正在触发第 {step.attempt + 1} 次自愈重试...",
                            state="running",
                        )
                    elif step.state == AgentState.FINISHED:
                        status_box.update(label="分析完成（FINISHED）", state="complete", expanded=False)
                    elif step.state == AgentState.FAILED:
                        status_box.update(label="分析失败（FAILED）", state="error", expanded=True)

                    _render_step_event(step)

                result = orchestrator.run(
                    csv_path=target_csv_path,
                    question=question.strip(),
                    output_dir=run_dir,
                    on_step=_on_step,
                )
        except RuntimeError as exc:
            st.error(f"沙箱运行环境不可用：{exc}")
            return

        st.session_state["last_result"] = result
        st.session_state["last_step_events"] = step_events
        st.session_state["last_run_dir"] = run_dir

    elif "last_result" in st.session_state:
        saved_result: RunResult = st.session_state["last_result"]
        saved_events: list[StepRecord] = st.session_state.get("last_step_events", [])
        state_str = (
            "complete" if saved_result.final_state == AgentState.FINISHED else "error"
        )
        label_str = (
            "上次执行记录（FINISHED）"
            if saved_result.final_state == AgentState.FINISHED
            else "上次执行记录（FAILED）"
        )
        with st.status(label_str, state=state_str, expanded=False):
            for event in saved_events:
                _render_step_event(event)

    # 4. 结果交付区
    if "last_result" in st.session_state:
        st.divider()
        _render_result_delivery(
            result=st.session_state["last_result"],
            run_dir=st.session_state.get("last_run_dir"),
        )


if __name__ == "__main__":
    main()

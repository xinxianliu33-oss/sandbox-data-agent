import json
import mimetypes
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pandas as pd
import streamlit as st

from src.agent.profiler import DatasetProfile, profile_csv
from src.agent.prompts import truncate_stderr
from src.config import settings
from src.sandbox.docker_runner import DockerSandboxRunner

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_sales.csv"
UPLOADS_DIR = PROJECT_ROOT / "runs" / "uploads"
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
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


def _render_sse_event(event: dict[str, Any]) -> None:
    stage = event.get("stage", "")
    content = str(event.get("content", "") or "")
    meta = event.get("meta") or {}

    if stage == "profiling":
        st.caption(
            f"✅ **[PROFILING]** {content} · `{float(meta.get('latency_ms', 0)):.0f} ms`"
        )
    elif stage == "rag_retrieve":
        docs = meta.get("retrieved_docs") or []
        doc_ids = meta.get("retrieved_doc_ids") or []
        label = (
            f"📚 业务口径召回 (RAG_RETRIEVE) | 命中 {len(doc_ids)} 条 · "
            f"{float(meta.get('latency_ms', 0)):.0f} ms"
        )
        with st.expander(label, expanded=False):
            if docs:
                for doc in docs:
                    st.markdown(
                        f"- **[{doc.get('id', '')}] {doc.get('metric_name', '')}** "
                        f"(RRF={doc.get('rrf_score', 0)})\n"
                        f"  - 字段：`{doc.get('table_or_fields', '')}`\n"
                        f"  - 口径：{doc.get('formula_and_rules', '')}"
                    )
            else:
                st.info(content or "未召回相关业务口径。")
    elif stage == "code_gen":
        attempt = meta.get("attempt", 0)
        tokens_used = meta.get("tokens_used", 0)
        latency_ms = float(meta.get("latency_ms", 0))
        label = (
            f"💡 Attempt {attempt} · 代码生成 (CODE_GEN) | "
            f"{tokens_used} tokens · {latency_ms:.0f} ms"
        )
        with st.expander(label, expanded=False):
            thought = str(meta.get("thought", "") or "")
            if thought:
                st.markdown("**模型思考摘要**")
                st.markdown(thought)
            if content:
                st.markdown("**生成代码**")
                st.code(content, language="python")
            else:
                st.warning("未从模型回复中提取到可执行 Python 代码块。")
    elif stage == "ast_check":
        attempt = meta.get("attempt", 0)
        ast_blocked = bool(meta.get("ast_blocked", False))
        ast_violations = meta.get("ast_violations") or []
        latency_ms = float(meta.get("latency_ms", 0))
        if ast_blocked or ast_violations:
            status_tag = (
                f"拦截 ({len(ast_violations)} 项违规)"
                if ast_blocked
                else f"语法错误 ({len(ast_violations)} 项)"
            )
            label = (
                f"🛡️ Attempt {attempt} · AST 静态安全检查 (AST_CHECK) | "
                f"{status_tag} · {latency_ms:.2f} ms"
            )
            with st.expander(label, expanded=False):
                st.error(
                    "静态 AST 安全门卫拦截了本次代码执行（未进入沙箱进程），"
                    "违规明细已转为反思上下文反馈给模型修复："
                )
                for violation in ast_violations:
                    st.markdown(f"- `{violation}`")
        else:
            st.caption(
                f"🛡️ **[AST_CHECK]** Attempt {attempt} 静态安检通过（0 违规）· `{latency_ms:.2f} ms`"
            )
    elif stage == "sandbox_exec":
        attempt = meta.get("attempt", 0)
        success = bool(meta.get("success", False))
        timed_out = bool(meta.get("timed_out", False))
        returncode = meta.get("returncode", -1)
        duration_ms = float(meta.get("duration_ms", 0))
        output_files = meta.get("output_files") or []
        stdout = str(meta.get("stdout", "") or "")
        stderr = str(meta.get("stderr", "") or "")

        if success:
            status_tag = "成功 (returncode=0)"
        elif timed_out:
            status_tag = "超时 (timed_out=True)"
        else:
            status_tag = f"失败 (returncode={returncode})"

        label = (
            f"🧪 Attempt {attempt} · 沙箱执行 (SANDBOX_RUN) | "
            f"{status_tag} · {duration_ms:.0f} ms"
        )
        with st.expander(label, expanded=not success):
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("退出码", returncode)
            col_b.metric("执行耗时", f"{duration_ms:.0f} ms")
            col_c.metric("新产物数", len(output_files))

            if stdout.strip():
                st.markdown("**stdout 输出**")
                st.code(stdout.strip(), language="text")

            if not success:
                err_text = truncate_stderr(stderr.strip()) or "未知执行错误"
                st.error(f"沙箱执行错误（截断后 stderr）：\n\n{err_text}")
    elif stage == "self_heal":
        attempt = meta.get("attempt", 0)
        next_attempt = meta.get("next_attempt", attempt + 1)
        st.warning(
            f"🔄 **[SELF_HEAL]** 第 {attempt} 轮执行失败，"
            f"正在触发第 {next_attempt} 次自愈重试，将报错上下文反馈给模型修复..."
        )
    elif stage == "final":
        final_state = meta.get("final_state", "FAILED")
        retries = meta.get("retries", 0)
        if final_state == "FINISHED":
            st.success(f"🎉 **[FINISHED]** 在第 {retries} 轮重试后执行成功并完成分析。")
        else:
            st.error(f"❌ **[FAILED]** 已达到重试上限或发生不可恢复错误（重试 {retries} 次）。")
    elif stage == "error":
        st.error(f"❌ **[ERROR]** {content}")


def _update_status_box(status_box: Any, event: dict[str, Any]) -> None:
    stage = event.get("stage", "")
    meta = event.get("meta") or {}
    attempt = meta.get("attempt", 0)

    if stage == "profiling":
        status_box.update(label="数据探查完成，正在准备业务口径与代码生成...", state="running")
    elif stage == "rag_retrieve":
        doc_ids = meta.get("retrieved_doc_ids") or []
        status_box.update(label=f"已召回 {len(doc_ids)} 条业务口径，正在生成分析代码...", state="running")
    elif stage == "code_gen":
        status_box.update(label=f"Attempt {attempt}：代码已生成，正在进行 AST 静态安全检查...", state="running")
    elif stage == "ast_check":
        if meta.get("ast_blocked") or meta.get("ast_violations"):
            status_box.update(label=f"Attempt {attempt}：AST 静态安全检查拦截了违规代码...", state="running")
        else:
            status_box.update(label=f"Attempt {attempt}：AST 静态安全检查通过，进入沙箱执行...", state="running")
    elif stage == "sandbox_exec":
        status_box.update(label=f"Attempt {attempt}：沙箱执行已结束，正在检查结果...", state="running")
    elif stage == "self_heal":
        status_box.update(label=f"正在触发第 {meta.get('next_attempt', attempt + 1)} 次自愈重试...", state="running")
    elif stage == "final":
        if meta.get("final_state") == "FINISHED":
            status_box.update(label="分析完成（FINISHED）", state="complete", expanded=False)
        else:
            status_box.update(label="分析失败（FAILED）", state="error", expanded=True)
    elif stage == "error":
        status_box.update(label="请求执行异常（ERROR）", state="error", expanded=True)


def _render_result_delivery(final_event: dict[str, Any]) -> None:
    meta = final_event.get("meta") or {}
    final_state = meta.get("final_state", "FAILED")
    final_stdout = str(final_event.get("content", "") or "")
    total_latency_ms = float(meta.get("total_latency_ms", 0.0))
    total_tokens = int(meta.get("total_tokens", 0))
    retries = int(meta.get("retries", 0))
    run_dir = meta.get("run_dir")
    retrieved_doc_ids = meta.get("retrieved_doc_ids") or []
    error_message = meta.get("error_message")
    output_files = meta.get("output_files") or []

    st.subheader("结果交付")

    col1, col2, col3 = st.columns(3)
    state_label = "✅ FINISHED" if final_state == "FINISHED" else "❌ FAILED"
    col1.metric("最终状态", state_label)
    col2.metric("总耗时", f"{total_latency_ms / 1000:.2f} s")
    col3.metric("总 Token 消耗", f"{total_tokens:,}")

    caption_parts: list[str] = []
    if run_dir:
        caption_parts.append(f"本次任务目录：`{run_dir}`")
    caption_parts.append(f"重试次数：{retries}")
    if retrieved_doc_ids:
        caption_parts.append(f"召回口径：{', '.join(retrieved_doc_ids)}")
    st.caption(" · ".join(caption_parts))

    if error_message:
        st.error(f"任务执行失败：\n\n{error_message}")

    st.markdown("#### 分析结论（stdout）")
    if final_stdout.strip():
        st.code(final_stdout.strip(), language="text")
    else:
        st.info("本次运行无标准输出内容。")

    if output_files:
        st.markdown("#### 生成产物与图表")
        for idx, file_str in enumerate(output_files):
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
    st.caption("纯 Python 自愈状态机驱动 · FastAPI SSE 流式解耦 · 隔离沙箱执行与可视化交付")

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
        use_rag = st.checkbox(
            "启用业务口径知识库 (RAG)",
            value=True,
            help="启用后将自动从指标口径知识库检索相关定义注入分析上下文。",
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

        st.divider()
        st.caption(f"后端服务：`{API_BASE_URL}`")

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

        if runner_choice == RUNNER_DOCKER_LABEL and not docker_ready:
            st.error(
                "无法启动 Docker 隔离沙箱，请先启动 Docker Desktop 并确保镜像已构建，"
                "或在左侧边栏切换回 Local Subprocess 模式。\n\n"
                f"详细信息：{docker_error}"
            )
            return

        if source_mode == "upload" and uploaded_bytes is not None:
            safe_csv_name = Path(data_label).name
            if not safe_csv_name.lower().endswith(".csv"):
                safe_csv_name = f"{safe_csv_name}.csv"
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            upload_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}_{uuid4().hex[:6]}_{safe_csv_name}"
            target_csv_path = (UPLOADS_DIR / upload_name).resolve()
            target_csv_path.write_bytes(uploaded_bytes)
            csv_path_param = target_csv_path.relative_to(PROJECT_ROOT).as_posix()
        else:
            csv_path_param = "data/sample_sales.csv"

        payload = {
            "question": question.strip(),
            "csv_path": csv_path_param,
            "use_rag": use_rag,
            "max_retries": max_retries,
            "sandbox_timeout": sandbox_timeout,
            "runner": "docker" if runner_choice == RUNNER_DOCKER_LABEL else "local",
        }

        sse_events: list[dict[str, Any]] = []
        final_event: dict[str, Any] | None = None

        try:
            with st.status("正在连接 FastAPI 流式服务执行数据分析...", expanded=True) as status_box:
                with httpx.Client(timeout=None) as client:
                    with client.stream(
                        "POST",
                        f"{API_BASE_URL}/api/analyze/stream",
                        json=payload,
                    ) as resp:
                        if resp.status_code != 200:
                            body = resp.read().decode("utf-8", errors="replace")
                            try:
                                err_payload = json.loads(body)
                                err_msg = err_payload.get("content") or err_payload.get("detail") or body
                            except json.JSONDecodeError:
                                err_msg = body or f"HTTP {resp.status_code}"
                            status_box.update(label=f"请求被拒绝 (HTTP {resp.status_code})", state="error", expanded=True)
                            st.error(f"服务端返回错误（HTTP {resp.status_code}）：{err_msg}")
                            return

                        for raw_line in resp.iter_lines():
                            if not raw_line or not raw_line.startswith("data:"):
                                continue
                            event = json.loads(raw_line[5:].strip())
                            sse_events.append(event)
                            _update_status_box(status_box, event)
                            _render_sse_event(event)
                            if event.get("stage") == "final":
                                final_event = event
        except httpx.ConnectError:
            st.error(
                f"无法连接到后端分析服务 `{API_BASE_URL}`。"
                "请先启动 FastAPI 服务（`uv run uvicorn src.api_server:app --host 127.0.0.1 --port 8000`）。"
            )
            return
        except httpx.HTTPError as exc:
            st.error(f"HTTP 流式调用失败：{exc}")
            return

        if final_event is not None:
            st.session_state["last_final_event"] = final_event
            st.session_state["last_sse_events"] = sse_events

    elif "last_final_event" in st.session_state:
        saved_final: dict[str, Any] = st.session_state["last_final_event"]
        saved_events: list[dict[str, Any]] = st.session_state.get("last_sse_events", [])
        final_state = (saved_final.get("meta") or {}).get("final_state", "FAILED")
        state_str = "complete" if final_state == "FINISHED" else "error"
        label_str = (
            "上次执行记录（FINISHED）"
            if final_state == "FINISHED"
            else "上次执行记录（FAILED）"
        )
        with st.status(label_str, state=state_str, expanded=False):
            for event in saved_events:
                _render_sse_event(event)

    # 4. 结果交付区
    if "last_final_event" in st.session_state:
        st.divider()
        _render_result_delivery(st.session_state["last_final_event"])


if __name__ == "__main__":
    main()

from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

FALLBACK_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "gbk", "latin1")
DEFAULT_MAX_STR_LEN = 50
DEFAULT_SAMPLE_SIZE = 5
DEFAULT_TOP_K = 3


def _truncate_text(value: Any, max_len: int = DEFAULT_MAX_STR_LEN) -> str:
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    return f"{text[: max_len - 3]}..."


def _format_number(value: float | None) -> str:
    if value is None:
        return "N/A"
    if value == 0:
        return "0"
    abs_val = abs(value)
    if abs_val >= 1e9 or abs_val < 1e-4:
        return f"{value:.4g}"
    formatted = f"{value:.4f}".rstrip("0").rstrip(".")
    return formatted if formatted != "-0" else "0"


def _escape_md_pipes(text: str) -> str:
    return text.replace("|", r"\|")


def _format_md_cell(value: Any, max_len: int = DEFAULT_MAX_STR_LEN) -> str:
    if value is None:
        return "NULL"
    text = _truncate_text(value, max_len=max_len)
    return _escape_md_pipes(text)


def _to_python_scalar(value: Any) -> Any:
    if value is None:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        return value.item()
    return value


def _is_numeric_column(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
    )


def _read_csv_with_fallback(path: Path) -> tuple[pd.DataFrame, str]:
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Only CSV files are supported, got: {path.name}")

    last_error: UnicodeDecodeError | None = None
    for encoding in FALLBACK_ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=encoding)
            return df, encoding
        except UnicodeDecodeError as exc:
            last_error = exc

    assert last_error is not None
    raise UnicodeDecodeError(
        last_error.encoding,
        last_error.object,
        last_error.start,
        last_error.end,
        f"Failed to decode {path} with encodings {FALLBACK_ENCODINGS}",
    ) from last_error


class ValueFrequency(BaseModel):
    value: str
    count: int


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    missing_count: int
    missing_rate: float
    unique_count: int
    min_value: float | None = None
    median_value: float | None = None
    max_value: float | None = None
    top_values: list[ValueFrequency] | None = None

    def summary_text(self) -> str:
        if (
            self.min_value is not None
            or self.median_value is not None
            or self.max_value is not None
        ):
            return (
                f"min={_format_number(self.min_value)}, "
                f"median={_format_number(self.median_value)}, "
                f"max={_format_number(self.max_value)}"
            )
        if self.top_values is not None:
            if not self.top_values:
                return "N/A (all missing)"
            return ", ".join(
                f"{_escape_md_pipes(item.value)} ({item.count})"
                for item in self.top_values
            )
        return "N/A (all missing)"


class DatasetProfile(BaseModel):
    file_path: str
    row_count: int
    col_count: int
    encoding: str
    columns: list[ColumnProfile] = Field(default_factory=list)
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)

    def to_prompt_text(self, max_cell_len: int = DEFAULT_MAX_STR_LEN) -> str:
        lines: list[str] = [
            "### Dataset Overview",
            f"- **File**: `{self.file_path}`",
            f"- **Shape**: {self.row_count} rows x {self.col_count} columns",
            f"- **Encoding**: `{self.encoding}`",
            "",
            "### Columns",
            "| Column | Dtype | Missing | Unique | Summary |",
            "| --- | --- | --- | --- | --- |",
        ]

        for col in self.columns:
            missing_str = f"{col.missing_count} ({col.missing_rate:.1%})"
            col_name = _format_md_cell(col.name, max_len=max_cell_len)
            lines.append(
                f"| {col_name} | `{col.dtype}` | {missing_str} | "
                f"{col.unique_count} | {col.summary_text()} |"
            )

        lines.append("")
        lines.append(f"### Sample Rows (First {len(self.sample_rows)})")

        if self.sample_rows and self.columns:
            headers = [col.name for col in self.columns]
            header_line = "| " + " | ".join(
                _format_md_cell(h, max_len=max_cell_len) for h in headers
            ) + " |"
            sep_line = "| " + " | ".join("---" for _ in headers) + " |"
            lines.extend([header_line, sep_line])
            for row in self.sample_rows:
                cells = [
                    _format_md_cell(row.get(h), max_len=max_cell_len)
                    for h in headers
                ]
                lines.append("| " + " | ".join(cells) + " |")
        else:
            lines.append("_No sample rows available._")

        return "\n".join(lines)


def profile_csv(
    file_path: str | Path,
    max_str_len: int = DEFAULT_MAX_STR_LEN,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> DatasetProfile:
    path = Path(file_path)
    df, encoding = _read_csv_with_fallback(path)

    row_count, col_count = df.shape
    column_profiles: list[ColumnProfile] = []

    for col_name in df.columns:
        series = df[col_name]
        missing_count = int(series.isna().sum())
        missing_rate = (missing_count / row_count) if row_count > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))

        min_value: float | None = None
        median_value: float | None = None
        max_value: float | None = None
        top_values: list[ValueFrequency] | None = None

        if _is_numeric_column(series):
            non_null = series.dropna()
            if not non_null.empty:
                min_value = float(non_null.min())
                median_value = float(non_null.median())
                max_value = float(non_null.max())
        else:
            value_counts = series.dropna().value_counts().head(DEFAULT_TOP_K)
            top_values = [
                ValueFrequency(
                    value=_truncate_text(val, max_len=max_str_len),
                    count=int(cnt),
                )
                for val, cnt in value_counts.items()
            ]

        column_profiles.append(
            ColumnProfile(
                name=str(col_name),
                dtype=str(series.dtype),
                missing_count=missing_count,
                missing_rate=missing_rate,
                unique_count=unique_count,
                min_value=min_value,
                median_value=median_value,
                max_value=max_value,
                top_values=top_values,
            )
        )

    sample_rows = [
        {str(col): _to_python_scalar(val) for col, val in record.items()}
        for record in df.head(sample_size).to_dict(orient="records")
    ]

    return DatasetProfile(
        file_path=str(path),
        row_count=int(row_count),
        col_count=int(col_count),
        encoding=encoding,
        columns=column_profiles,
        sample_rows=sample_rows,
    )

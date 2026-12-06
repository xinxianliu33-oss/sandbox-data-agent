from pathlib import Path

import pytest

from src.agent.profiler import ColumnProfile, DatasetProfile, profile_csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_SALES_PATH = PROJECT_ROOT / "data" / "sample_sales.csv"


def _col_by_name(profile: DatasetProfile, name: str) -> ColumnProfile:
    for col in profile.columns:
        if col.name == name:
            return col
    raise KeyError(f"Column {name!r} not found")


def test_profile_sample_sales_csv() -> None:
    profile = profile_csv(SAMPLE_SALES_PATH)

    assert isinstance(profile, DatasetProfile)
    assert profile.row_count == 8
    assert profile.col_count == 7
    assert profile.encoding == "utf-8-sig"
    assert [c.name for c in profile.columns] == [
        "order_id",
        "order_date",
        "region",
        "category",
        "units_sold",
        "unit_price",
        "discount",
    ]

    # Numeric columns: min / median / max
    order_id = _col_by_name(profile, "order_id")
    assert order_id.unique_count == 8
    assert order_id.min_value == pytest.approx(1001.0)
    assert order_id.median_value == pytest.approx(1004.5)
    assert order_id.max_value == pytest.approx(1008.0)
    assert order_id.top_values is None

    units_sold = _col_by_name(profile, "units_sold")
    assert units_sold.unique_count == 7
    assert units_sold.min_value == pytest.approx(1.0)
    assert units_sold.median_value == pytest.approx(5.0)
    assert units_sold.max_value == pytest.approx(20.0)

    discount = _col_by_name(profile, "discount")
    assert discount.unique_count == 5
    assert discount.min_value == pytest.approx(0.0)
    assert discount.median_value == pytest.approx(0.05)
    assert discount.max_value == pytest.approx(0.2)

    # Non-numeric columns: top 3 frequent values
    region = _col_by_name(profile, "region")
    assert region.unique_count == 4
    assert region.min_value is None
    assert region.top_values is not None
    assert len(region.top_values) == 3
    assert region.top_values[0].value == "East"
    assert region.top_values[0].count == 3

    # unit_price contains "$480.0", so pandas treats it as non-numeric
    unit_price = _col_by_name(profile, "unit_price")
    assert unit_price.top_values is not None
    assert unit_price.top_values[0].value == "199.9"
    assert unit_price.top_values[0].count == 2

    # First 5 raw sample rows
    assert len(profile.sample_rows) == 5
    assert profile.sample_rows[0]["order_id"] == 1001
    assert profile.sample_rows[2]["order_id"] == 1003
    assert profile.sample_rows[2]["units_sold"] is None
    assert profile.sample_rows[4]["unit_price"] == "$480.0"

    # Markdown prompt text
    prompt_text = profile.to_prompt_text()
    assert "### Dataset Overview" in prompt_text
    assert "8 rows x 7 columns" in prompt_text
    assert "### Columns" in prompt_text
    assert "min=1, median=5, max=20" in prompt_text
    assert "East (3)" in prompt_text
    assert "### Sample Rows (First 5)" in prompt_text
    assert "NULL" in prompt_text


def test_missing_value_statistics(tmp_path: Path) -> None:
    # Verify missing counts and rates on sample_sales.csv
    profile = profile_csv(SAMPLE_SALES_PATH)
    expected_missing = {
        "order_id": (0, 0.0),
        "order_date": (0, 0.0),
        "region": (0, 0.0),
        "category": (0, 0.0),
        "units_sold": (1, 1 / 8),
        "unit_price": (0, 0.0),
        "discount": (1, 1 / 8),
    }
    for col_name, (exp_count, exp_rate) in expected_missing.items():
        col = _col_by_name(profile, col_name)
        assert col.missing_count == exp_count
        assert col.missing_rate == pytest.approx(exp_rate)

    # Verify all-missing column and long-string truncation
    long_note = "A" * 80
    csv_file = tmp_path / "edge_cases.csv"
    csv_file.write_text(
        f"id,all_empty,note\n1,,{long_note}\n2,,{long_note}\n3,,short\n",
        encoding="utf-8",
    )
    edge_profile = profile_csv(csv_file, max_str_len=20)

    all_empty = _col_by_name(edge_profile, "all_empty")
    assert all_empty.missing_count == 3
    assert all_empty.missing_rate == pytest.approx(1.0)
    assert all_empty.unique_count == 0
    assert all_empty.min_value is None

    note = _col_by_name(edge_profile, "note")
    assert note.top_values is not None
    assert note.top_values[0].count == 2
    assert len(note.top_values[0].value) == 20
    assert note.top_values[0].value.endswith("...")


def test_gbk_encoding_fallback(tmp_path: Path) -> None:
    gbk_csv = tmp_path / "cn_sales_gbk.csv"
    content = (
        "城市,品类,销售额\n"
        "北京,电子产品,1200.5\n"
        "上海,家居用品,850.0\n"
        "北京,办公用品,\n"
    )
    gbk_csv.write_bytes(content.encode("gbk"))

    profile = profile_csv(gbk_csv)

    assert profile.encoding == "gbk"
    assert profile.row_count == 3
    assert profile.col_count == 3
    assert [c.name for c in profile.columns] == ["城市", "品类", "销售额"]

    city = _col_by_name(profile, "城市")
    assert city.unique_count == 2
    assert city.top_values is not None
    assert city.top_values[0].value == "北京"
    assert city.top_values[0].count == 2

    sales = _col_by_name(profile, "销售额")
    assert sales.missing_count == 1
    assert sales.missing_rate == pytest.approx(1 / 3)
    assert sales.min_value == pytest.approx(850.0)
    assert sales.max_value == pytest.approx(1200.5)

    prompt_text = profile.to_prompt_text()
    assert "`gbk`" in prompt_text
    assert "北京 (2)" in prompt_text

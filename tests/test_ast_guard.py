import pytest

from src.sandbox.ast_guard import (
    ASTCheckResult,
    ASTSecurityGuard,
    DEFAULT_ALLOWED_MODULES,
)


@pytest.fixture
def guard() -> ASTSecurityGuard:
    return ASTSecurityGuard()


# 1. 合法放行
def test_allows_standard_data_analysis_code(guard: ASTSecurityGuard) -> None:
    code = """
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    df = pd.read_csv("data/sample_sales.csv")
    df["unit_price"] = (
        df["unit_price"].astype(str).str.replace("$", "", regex=False).astype(float)
    )
    df["revenue"] = df["units_sold"].fillna(0) * df["unit_price"]
    summary = df.groupby("region")["revenue"].agg(["sum", "mean"])
    print(type(df))
    print(np.round(summary["sum"].values, 2))

    items = ["a", "b", "c"]
    items.remove("b")

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    ax = summary["sum"].plot(kind="bar")
    ax.set_title("Revenue by Region")
    plt.savefig(out_dir / "revenue.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
"""
    result = guard.check(code)
    assert isinstance(result, ASTCheckResult)
    assert result.is_safe is True
    assert result.has_syntax_error is False
    assert result.has_security_violation is False
    assert result.violations == []
    assert result.to_feedback() == ""


# 2. 高危导入拦截
@pytest.mark.parametrize(
    ("code", "expected_rule"),
    [
        ("import os", "disallowed_import"),
        ("import subprocess as sp", "disallowed_import"),
        ("from socket import create_connection", "disallowed_import"),
        ("from . import utils", "relative_import"),
        ("import requests", "disallowed_import"),
    ],
)
def test_blocks_disallowed_and_relative_imports(
    guard: ASTSecurityGuard,
    code: str,
    expected_rule: str,
) -> None:
    result = guard.check(code)
    assert result.is_safe is False
    assert result.has_syntax_error is False
    assert result.has_security_violation is True
    assert any(v.rule == expected_rule for v in result.violations)
    feedback = result.to_feedback()
    assert expected_rule in feedback
    assert "Line 1" in feedback


# 3. 动态执行与别名绕过拦截
@pytest.mark.parametrize(
    ("code", "expected_rule"),
    [
        ('eval("1+1")', "forbidden_call"),
        ('exec("import os")', "forbidden_call"),
        ('__import__("os")', "forbidden_call"),
        ('f = eval\nf("1")', "forbidden_builtin"),
        ('import pandas as pd\ngetattr(pd, "__builtins__")', "forbidden_call"),
        ('open("/etc/passwd")', "forbidden_call"),
        ('type("X", (), {})', "forbidden_call"),
        ('print(eval("1+1"))', "forbidden_call"),
    ],
)
def test_blocks_dynamic_execution_and_alias_bypass(
    guard: ASTSecurityGuard,
    code: str,
    expected_rule: str,
) -> None:
    result = guard.check(code)
    assert result.is_safe is False
    assert result.has_syntax_error is False
    assert result.has_security_violation is True
    assert any(v.rule == expected_rule for v in result.violations)
    feedback = result.to_feedback()
    assert expected_rule in feedback
    assert "pandas" in feedback


def test_allows_single_arg_type_but_blocks_three_arg_type(
    guard: ASTSecurityGuard,
) -> None:
    assert guard.check("x = 1\nprint(type(x))").is_safe is True

    blocked = guard.check('DynamicCls = type("X", (), {})')
    assert blocked.is_safe is False
    assert blocked.has_security_violation is True
    assert blocked.violations[0].rule == "forbidden_call"


# 4. 魔术属性逃逸链拦截
@pytest.mark.parametrize(
    "code",
    [
        "().__class__.__bases__[0].__subclasses__()",
        "def func():\n    pass\nx = func.__globals__",
        '__builtins__["eval"]',
    ],
)
def test_blocks_dunder_escape_chains(guard: ASTSecurityGuard, code: str) -> None:
    result = guard.check(code)
    assert result.is_safe is False
    assert result.has_syntax_error is False
    assert result.has_security_violation is True
    assert all(v.rule == "dunder_access" for v in result.violations)
    assert len(result.violations) >= 1
    assert "dunder_access" in result.to_feedback()


# 5. 高危属性方法拦截
@pytest.mark.parametrize(
    "code",
    [
        'from pathlib import Path\nPath("a.csv").unlink()',
        'from pathlib import Path\nPath("/etc/passwd").read_text()',
    ],
)
def test_blocks_forbidden_attributes(guard: ASTSecurityGuard, code: str) -> None:
    result = guard.check(code)
    assert result.is_safe is False
    assert result.has_syntax_error is False
    assert result.has_security_violation is True
    assert any(v.rule == "forbidden_attribute" for v in result.violations)
    feedback = result.to_feedback()
    assert "forbidden_attribute" in feedback
    assert "Line 2" in feedback


# 6. 语法错误处理
def test_handles_syntax_error_without_marking_security_violation(
    guard: ASTSecurityGuard,
) -> None:
    result = guard.check("def broken(:")
    assert result.is_safe is False
    assert result.has_syntax_error is True
    assert result.has_security_violation is False
    assert len(result.violations) == 1
    assert result.violations[0].rule == "syntax_error"
    assert result.violations[0].lineno == 1
    feedback = result.to_feedback()
    assert "syntax_error" in feedback
    assert "Line 1" in feedback


# 7. 自定义配置项测试
def test_custom_allowed_modules_override() -> None:
    permissive_guard = ASTSecurityGuard(
        allowed_modules=DEFAULT_ALLOWED_MODULES | {"yaml"}
    )
    assert permissive_guard.check("import yaml\nprint(1)").is_safe is True

    strict_guard = ASTSecurityGuard(allowed_modules={"pandas", "numpy"})
    assert strict_guard.check("import pandas as pd").is_safe is True
    blocked = strict_guard.check("import pathlib")
    assert blocked.is_safe is False
    assert blocked.has_security_violation is True
    assert blocked.violations[0].rule == "disallowed_import"

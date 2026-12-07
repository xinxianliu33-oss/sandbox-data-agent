import ast
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, Field

ViolationRule = Literal[
    "syntax_error",
    "disallowed_import",
    "relative_import",
    "forbidden_call",
    "forbidden_builtin",
    "dunder_access",
    "forbidden_attribute",
]

DEFAULT_ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "pandas",
        "numpy",
        "matplotlib",
        "seaborn",
        "scipy",
        "sklearn",
        "statsmodels",
        "math",
        "statistics",
        "datetime",
        "time",
        "re",
        "json",
        "csv",
        "collections",
        "itertools",
        "functools",
        "decimal",
        "fractions",
        "io",
        "typing",
        "warnings",
        "operator",
        "string",
        "copy",
        "pathlib",
    }
)

DEFAULT_FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "memoryview",
    }
)

DEFAULT_FORBIDDEN_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "system",
        "popen",
        "unlink",
        "rmdir",
        "rmtree",
        "chmod",
        "chown",
        "execv",
        "execve",
        "execl",
        "spawnl",
        "spawnv",
        "fork",
        "kill",
        "read_text",
        "write_text",
        "read_bytes",
        "write_bytes",
    }
)

DEFAULT_ALLOWED_DUNDERS: frozenset[str] = frozenset({"__name__"})


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


class ASTViolation(BaseModel):
    rule: ViolationRule
    message: str
    lineno: int | None = None
    col_offset: int | None = None


class ASTCheckResult(BaseModel):
    is_safe: bool
    has_syntax_error: bool = False
    has_security_violation: bool = False
    violations: list[ASTViolation] = Field(default_factory=list)

    def to_feedback(self) -> str:
        if not self.violations:
            return ""

        header = (
            "Static syntax check failed:"
            if self.has_syntax_error
            else f"Static AST security check blocked execution ({len(self.violations)} violation(s)):"
        )
        lines: list[str] = [header]

        for violation in self.violations:
            loc = f"Line {violation.lineno} " if violation.lineno is not None else ""
            lines.append(f"- {loc}[{violation.rule}]: {violation.message}")

        triggered_rules = {v.rule for v in self.violations}
        suggestions: list[str] = []

        if "syntax_error" in triggered_rules:
            suggestions.append(
                "Fix the Python syntax error and return a complete, valid Python script."
            )
        if triggered_rules & {"disallowed_import", "relative_import"}:
            suggestions.append(
                "Do not import disallowed modules (such as os, subprocess, socket, requests) "
                "or use relative imports. Stick to allowed data libraries (e.g., pandas, numpy, matplotlib, pathlib)."
            )
        if triggered_rules & {"forbidden_call", "forbidden_builtin"}:
            suggestions.append(
                "Do not call or reference eval, exec, compile, __import__, open, getattr, or 3-argument type(). "
                "Use pandas/matplotlib directly to read CSV data and save output files/charts."
            )
        if "dunder_access" in triggered_rules:
            suggestions.append(
                "Do not access dunder names or attributes such as __class__, __subclasses__, __globals__, or __builtins__."
            )
        if "forbidden_attribute" in triggered_rules:
            suggestions.append(
                "Do not use restricted OS/file methods (e.g., system, popen, unlink, rmtree, read_text, write_text). "
                "Use pandas/matplotlib directly for data I/O."
            )

        if suggestions:
            lines.append("")
            lines.append("Suggested fixes:")
            for tip in suggestions:
                lines.append(f"- {tip}")

        return "\n".join(lines)


class _ASTSecurityVisitor(ast.NodeVisitor):
    def __init__(
        self,
        allowed_modules: frozenset[str],
        forbidden_builtins: frozenset[str],
        forbidden_attributes: frozenset[str],
        allowed_dunders: frozenset[str],
    ) -> None:
        self.allowed_modules = allowed_modules
        self.forbidden_builtins = forbidden_builtins
        self.forbidden_attributes = forbidden_attributes
        self.allowed_dunders = allowed_dunders
        self.violations: list[ASTViolation] = []
        self._handled_call_funcs: set[int] = set()

    def _add_violation(
        self,
        rule: ViolationRule,
        message: str,
        node: ast.AST,
    ) -> None:
        self.violations.append(
            ASTViolation(
                rule=rule,
                message=message,
                lineno=getattr(node, "lineno", None),
                col_offset=getattr(node, "col_offset", None),
            )
        )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top_module = alias.name.split(".")[0]
            if top_module not in self.allowed_modules:
                self._add_violation(
                    rule="disallowed_import",
                    message=(
                        f"Import of module '{alias.name}' "
                        f"(top-level '{top_module}') is not allowed."
                    ),
                    node=node,
                )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level > 0:
            rel_target = "." * node.level + (node.module or "")
            self._add_violation(
                rule="relative_import",
                message=f"Relative import '{rel_target}' is not allowed.",
                node=node,
            )
            return

        top_module = (node.module or "").split(".")[0]
        if top_module not in self.allowed_modules:
            self._add_violation(
                rule="disallowed_import",
                message=(
                    f"Import from module '{node.module}' "
                    f"(top-level '{top_module}') is not allowed."
                ),
                node=node,
            )

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in self.forbidden_builtins:
                self._add_violation(
                    rule="forbidden_call",
                    message=f"Calling forbidden builtin '{func_name}()' is not allowed.",
                    node=node,
                )
                self._handled_call_funcs.add(id(node.func))
            elif func_name == "type" and len(node.args) == 3:
                self._add_violation(
                    rule="forbidden_call",
                    message=(
                        "Dynamic class creation via 3-argument "
                        "'type(name, bases, dict)' is not allowed."
                    ),
                    node=node,
                )
                self._handled_call_funcs.add(id(node.func))
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and id(node) not in self._handled_call_funcs:
            if node.id in self.forbidden_builtins:
                self._add_violation(
                    rule="forbidden_builtin",
                    message=f"Referencing forbidden builtin '{node.id}' is not allowed.",
                    node=node,
                )
            elif _is_dunder(node.id) and node.id not in self.allowed_dunders:
                self._add_violation(
                    rule="dunder_access",
                    message=f"Access to dunder name '{node.id}' is not allowed.",
                    node=node,
                )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _is_dunder(node.attr):
            self._add_violation(
                rule="dunder_access",
                message=f"Access to dunder attribute '.{node.attr}' is not allowed.",
                node=node,
            )
        elif node.attr in self.forbidden_attributes:
            self._add_violation(
                rule="forbidden_attribute",
                message=f"Access to forbidden attribute '.{node.attr}' is not allowed.",
                node=node,
            )
        self.generic_visit(node)


class ASTSecurityGuard:
    def __init__(
        self,
        allowed_modules: Iterable[str] | None = None,
        forbidden_builtins: Iterable[str] | None = None,
        forbidden_attributes: Iterable[str] | None = None,
        allowed_dunders: Iterable[str] | None = None,
    ) -> None:
        self.allowed_modules: frozenset[str] = (
            DEFAULT_ALLOWED_MODULES
            if allowed_modules is None
            else frozenset(allowed_modules)
        )
        self.forbidden_builtins: frozenset[str] = (
            DEFAULT_FORBIDDEN_BUILTINS
            if forbidden_builtins is None
            else frozenset(forbidden_builtins)
        )
        self.forbidden_attributes: frozenset[str] = (
            DEFAULT_FORBIDDEN_ATTRIBUTES
            if forbidden_attributes is None
            else frozenset(forbidden_attributes)
        )
        self.allowed_dunders: frozenset[str] = (
            DEFAULT_ALLOWED_DUNDERS
            if allowed_dunders is None
            else frozenset(allowed_dunders)
        )

    def check(self, code: str) -> ASTCheckResult:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return ASTCheckResult(
                is_safe=False,
                has_syntax_error=True,
                has_security_violation=False,
                violations=[
                    ASTViolation(
                        rule="syntax_error",
                        message=exc.msg or str(exc),
                        lineno=exc.lineno,
                        col_offset=exc.offset,
                    )
                ],
            )

        visitor = _ASTSecurityVisitor(
            allowed_modules=self.allowed_modules,
            forbidden_builtins=self.forbidden_builtins,
            forbidden_attributes=self.forbidden_attributes,
            allowed_dunders=self.allowed_dunders,
        )
        visitor.visit(tree)

        if visitor.violations:
            return ASTCheckResult(
                is_safe=False,
                has_syntax_error=False,
                has_security_violation=True,
                violations=visitor.violations,
            )

        return ASTCheckResult(
            is_safe=True,
            has_syntax_error=False,
            has_security_violation=False,
            violations=[],
        )

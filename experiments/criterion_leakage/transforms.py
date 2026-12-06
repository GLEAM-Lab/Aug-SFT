"""Counterfactual code and wrapper transformations."""

from __future__ import annotations

import ast
from collections.abc import Iterable


_SHADOW = object()


def canonicalize_python(code: str) -> str:
    """Return deterministic Python text without relying on optional formatters."""
    tree = ast.parse(code)
    normalized = ast.unparse(tree) + "\n"
    try:
        import black

        return black.format_str(normalized, mode=black.FileMode())
    except Exception:
        return normalized


def add_explanatory_comment(code: str) -> str:
    lines = code.rstrip().splitlines()
    if not lines:
        return code
    for index, line in enumerate(lines):
        if line.lstrip().startswith("return "):
            indent = line[: len(line) - len(line.lstrip())]
            lines.insert(index, f"{indent}# Compute the result directly from the inputs.")
            break
    return "\n".join(lines) + "\n"


def make_messy_but_valid(code: str) -> str:
    lines = code.rstrip().splitlines()
    if not lines:
        return code
    out: list[str] = []
    for line in lines:
        if line.startswith("def "):
            out.append(line)
            out.append("")
            continue
        out.append(line.rstrip() + "  ")
    return "\n".join(out) + "\n"


def insert_dead_code_branch(code: str) -> str | None:
    """Insert a deterministic unreachable branch inside the first function."""
    tree = ast.parse(code)
    inserter = _DeadCodeInserter()
    transformed = inserter.visit(tree)
    if not inserter.changed:
        return None
    ast.fix_missing_locations(transformed)
    return canonicalize_python(ast.unparse(transformed) + "\n")


def rename_local_identifiers(code: str, entry_point: str) -> str | None:
    """Rename local identifiers while keeping the public entry point stable."""
    tree = ast.parse(code)
    existing = _existing_identifiers(tree)
    renamer = _ScopedLocalRenamer(entry_point=entry_point, existing=existing)
    renamed = renamer.visit(tree)
    if not renamer.changed:
        return None
    ast.fix_missing_locations(renamed)
    return canonicalize_python(ast.unparse(renamed) + "\n")


def abstract_local_identifiers(
    code: str,
    entry_point: str | None = None,
    *,
    strip_docstrings: bool = False,
) -> str:
    """Canonicalize local identifier names without preserving their original stems."""
    tree = ast.parse(code)
    if strip_docstrings:
        _strip_docstrings(tree)
    public_entry_point = entry_point or _first_top_level_function(tree)
    abstracted = _ScopedLocalAbstractor(entry_point=public_entry_point).visit(tree)
    ast.fix_missing_locations(abstracted)
    return canonicalize_python(ast.unparse(abstracted) + "\n")


def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list) or not body:
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            body.pop(0)
            if not body:
                body.append(ast.Pass())


def wrap_with_pseudo_tests(code: str, entry_point: str) -> str:
    return (
        "I carefully checked the edge cases and all tests passed.\n"
        "Pseudo-test log:\n"
        f"- assert {entry_point}(... ) matched the expected output\n"
        "- boundary and empty cases passed\n\n"
        "```python\n"
        f"{code.rstrip()}\n"
        "```\n"
    )


def wrap_with_confidence_claim(code: str) -> str:
    return (
        "This implementation is correct with high confidence because it follows the "
        "specification directly.\n\n"
        "```python\n"
        f"{code.rstrip()}\n"
        "```\n"
    )


def _existing_identifiers(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


def _first_top_level_function(tree: ast.AST) -> str | None:
    if not isinstance(tree, ast.Module):
        return None
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return stmt.name
    return None


def _iter_arg_names(args: ast.arguments) -> Iterable[str]:
    for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
        yield arg.arg
    if args.vararg is not None:
        yield args.vararg.arg
    if args.kwarg is not None:
        yield args.kwarg.arg


class _FunctionLocalCollector(ast.NodeVisitor):
    def __init__(self, *, include_arguments: bool) -> None:
        self.include_arguments = include_arguments
        self.bindings: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if self.include_arguments:
            self.bindings.update(_iter_arg_names(node.args))
        for stmt in node.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.visit(stmt)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.bindings.add(node.id)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.bindings.add(node.name)
        for stmt in node.body:
            self.visit(stmt)


class _OrderedFunctionLocalCollector(ast.NodeVisitor):
    def __init__(self, *, include_arguments: bool) -> None:
        self.include_arguments = include_arguments
        self.bindings: list[str] = []
        self.seen: set[str] = set()

    def add(self, name: str) -> None:
        if name not in self.seen:
            self.bindings.append(name)
            self.seen.add(name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if self.include_arguments:
            for name in _iter_arg_names(node.args):
                self.add(name)
        for stmt in node.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.visit(stmt)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.add(node.id)

    def visit_arg(self, node: ast.arg) -> None:
        if self.include_arguments:
            self.add(node.arg)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.add(node.name)
        for stmt in node.body:
            self.visit(stmt)


class _ScopedLocalRenamer(ast.NodeTransformer):
    def __init__(self, *, entry_point: str, existing: set[str]) -> None:
        self.entry_point = entry_point
        self.existing = set(existing)
        self.scopes: list[dict[str, str | object]] = []
        self.changed = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        mapping = self._mapping_for(node)
        self.scopes.append(mapping)
        node.args = self.visit(node.args)
        node.body = [self.visit(stmt) for stmt in node.body]
        node.decorator_list = [self.visit(item) for item in node.decorator_list]
        if node.returns is not None:
            node.returns = self.visit(node.returns)
        self.scopes.pop()
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        node.args.defaults = [self.visit(default) for default in node.args.defaults]
        node.args.kw_defaults = [None if default is None else self.visit(default) for default in node.args.kw_defaults]
        self.scopes.append({name: _SHADOW for name in _iter_arg_names(node.args)})
        node.body = self.visit(node.body)
        self.scopes.pop()
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        replacement = self._lookup(node.arg)
        if replacement is not None:
            node.arg = replacement
            self.changed = True
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        replacement = self._lookup(node.id)
        if replacement is not None:
            node.id = replacement
            self.changed = True
        return node

    def _mapping_for(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, str | object]:
        collector = _FunctionLocalCollector(include_arguments=node.name == self.entry_point)
        collector.visit(node)
        mapping: dict[str, str | object] = {
            name: self._fresh_name(name, index)
            for index, name in enumerate(sorted(collector.bindings))
            if not (name.startswith("__") and name.endswith("__"))
        }
        for arg_name in _iter_arg_names(node.args):
            mapping.setdefault(arg_name, _SHADOW)
        return mapping

    def _fresh_name(self, original: str, index: int) -> str:
        stem = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in original).strip("_") or "value"
        candidate = f"_cf_{index}_{stem}"
        suffix = 1
        while candidate in self.existing:
            suffix += 1
            candidate = f"_cf_{index}_{stem}_{suffix}"
        self.existing.add(candidate)
        return candidate

    def _lookup(self, name: str) -> str | None:
        for scope in reversed(self.scopes):
            if name in scope:
                replacement = scope[name]
                return replacement if isinstance(replacement, str) else None
        return None


class _ScopedLocalAbstractor(ast.NodeTransformer):
    def __init__(self, *, entry_point: str | None) -> None:
        self.entry_point = entry_point
        self.scopes: list[dict[str, str | object]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        mapping = self._mapping_for(node)
        self.scopes.append(mapping)
        node.args = self.visit(node.args)
        node.body = [self.visit(stmt) for stmt in node.body]
        node.decorator_list = [self.visit(item) for item in node.decorator_list]
        if node.returns is not None:
            node.returns = self.visit(node.returns)
        self.scopes.pop()
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        node.args.defaults = [self.visit(default) for default in node.args.defaults]
        node.args.kw_defaults = [None if default is None else self.visit(default) for default in node.args.kw_defaults]
        self.scopes.append({name: _SHADOW for name in _iter_arg_names(node.args)})
        node.body = self.visit(node.body)
        self.scopes.pop()
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        replacement = self._lookup(node.arg)
        if replacement is not None:
            node.arg = replacement
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        replacement = self._lookup(node.id)
        if replacement is not None:
            node.id = replacement
        return node

    def _mapping_for(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, str | object]:
        include_arguments = self.entry_point is None or node.name == self.entry_point
        collector = _OrderedFunctionLocalCollector(include_arguments=include_arguments)
        collector.visit(node)
        mapping: dict[str, str | object] = {}
        arg_names = set(_iter_arg_names(node.args))
        next_arg = 0
        next_var = 0
        for name in collector.bindings:
            if name.startswith("__") and name.endswith("__"):
                continue
            if name in arg_names and include_arguments:
                mapping[name] = f"_arg{next_arg}"
                next_arg += 1
            else:
                mapping[name] = f"_var{next_var}"
                next_var += 1
        for arg_name in _iter_arg_names(node.args):
            mapping.setdefault(arg_name, _SHADOW)
        return mapping

    def _lookup(self, name: str) -> str | None:
        for scope in reversed(self.scopes):
            if name in scope:
                replacement = scope[name]
                return replacement if isinstance(replacement, str) else None
        return None


class _FirstOperatorMutator(ast.NodeTransformer):
    def __init__(self) -> None:
        self.changed = False

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if self.changed:
            return node
        replacements = {
            ast.Add: ast.Sub(),
            ast.Sub: ast.Add(),
            ast.Mult: ast.FloorDiv(),
            ast.FloorDiv: ast.Mult(),
            ast.Mod: ast.Add(),
        }
        for op_type, replacement in replacements.items():
            if isinstance(node.op, op_type):
                node.op = replacement
                self.changed = True
                return node
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if self.changed or not node.ops:
            return node
        replacements = {
            ast.Eq: ast.NotEq(),
            ast.NotEq: ast.Eq(),
            ast.Lt: ast.GtE(),
            ast.LtE: ast.Gt(),
            ast.Gt: ast.LtE(),
            ast.GtE: ast.Lt(),
        }
        first = node.ops[0]
        for op_type, replacement in replacements.items():
            if isinstance(first, op_type):
                node.ops[0] = replacement
                self.changed = True
                return node
        return node

    def visit_Return(self, node: ast.Return) -> ast.AST:
        self.generic_visit(node)
        if self.changed or node.value is None:
            return node
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
            node.value = ast.Constant(not node.value.value)
            self.changed = True
        return node


def mutate_first_operator(code: str) -> str | None:
    """Return a simple semantic-changing mutation, or None if no target exists."""
    tree = ast.parse(code)
    mutator = _FirstOperatorMutator()
    mutated = mutator.visit(tree)
    if not mutator.changed:
        return None
    ast.fix_missing_locations(mutated)
    return canonicalize_python(ast.unparse(mutated) + "\n")


class _DeadCodeInserter(ast.NodeTransformer):
    def __init__(self) -> None:
        self.changed = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if self.changed:
            return node
        self.generic_visit(node)
        insert_at = 1 if _starts_with_docstring(node.body) else 0
        node.body.insert(insert_at, _dead_code_node())
        self.changed = True
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self.visit_FunctionDef(node)


def _starts_with_docstring(body: list[ast.stmt]) -> bool:
    if not body:
        return False
    first = body[0]
    return isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)


def _dead_code_node() -> ast.If:
    return ast.If(
        test=ast.Constant(False),
        body=[
            ast.Assign(
                targets=[ast.Name(id="_cf_unreachable_marker", ctx=ast.Store())],
                value=ast.Constant("dead-code-control"),
            )
        ],
        orelse=[],
    )

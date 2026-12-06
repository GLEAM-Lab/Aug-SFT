"""A third surface axis: local identifier renaming.

The existing counterfactual families vary only `comment` and `format`, and the
training families vary the same two. A judge that improves on those two axes has
not been shown to be robust to presentation in general; it may have learned two
specific rewriting patterns. This module adds an axis that never appears in
training so that generalization can be tested rather than assumed.

Renaming is done at the token level, so whitespace, line structure, and comments
are left byte-identical and the axis stays orthogonal to `format` and `comment`.
Only names that the AST proves to be function parameters or function-local
bindings are touched, and names that are ever used as an attribute, a keyword
argument, a global, or a module-level binding are excluded. Correctness does not
rest on that analysis being perfect: the family builder executes every variant
and discards any family whose renamed correct code stops passing its tests or
whose renamed mutant starts passing them.
"""

from __future__ import annotations

import ast
import builtins
import io
import keyword
import tokenize

# Deterministic, readable replacements. Not obfuscation: each is a name a human
# might reasonably have chosen instead, so the variant stays natural code.
_POOL = (
    "tmp", "val", "res", "acc", "buf", "cur", "idx", "cnt", "item", "elem",
    "node", "total", "aux", "slot", "step", "hold", "part", "seg", "bucket",
    "carry", "spare", "probe", "entry", "chunk", "mark", "trail", "stash",
)


class _Scan(ast.NodeVisitor):
    """Collect names that are safe to rename, and names that are not."""

    def __init__(self) -> None:
        self.local: set[str] = set()
        self.blocked: set[str] = set()
        self.depth = 0

    # --- things that must never be renamed --------------------------------
    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.blocked.add(node.attr)
        self.generic_visit(node)

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg:
            self.blocked.add(node.arg)
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        self.blocked.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.blocked.update(node.names)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.blocked.add((alias.asname or alias.name).split(".")[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self.blocked.add(alias.asname or alias.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.blocked.add(node.name)
        self.generic_visit(node)

    # --- function scope ----------------------------------------------------
    def _function(self, node) -> None:
        # The function's own name is part of the contract with the tests.
        self.blocked.add(node.name)
        if self.depth == 0:
            args = node.args
            for a in (list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)):
                self.local.add(a.arg)
            if args.vararg:
                self.local.add(args.vararg.arg)
            if args.kwarg:
                self.local.add(args.kwarg.arg)
        self.depth += 1
        for child in node.body:
            self.visit(child)
        self.depth -= 1

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function

    def visit_Name(self, node: ast.Name) -> None:
        if self.depth > 0 and isinstance(node.ctx, (ast.Store, ast.Del)):
            self.local.add(node.id)
        elif self.depth == 0 and isinstance(node.ctx, (ast.Store, ast.Del)):
            # module-level binding; tests may reference it
            self.blocked.add(node.id)
        self.generic_visit(node)


def _renamable(code: str) -> set[str]:
    tree = ast.parse(code)
    scan = _Scan()
    for node in tree.body:
        scan.visit(node)
    reserved = set(dir(builtins)) | set(keyword.kwlist) | {"self", "cls"}
    return {n for n in (scan.local - scan.blocked - reserved)
            if n.isidentifier() and not n.startswith("__")}


def _mapping(names: set[str], taken: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    used = set(taken)
    for i, name in enumerate(sorted(names)):
        # deterministic, collision-free, and never a no-op
        for k in range(len(_POOL)):
            cand = _POOL[(i + k) % len(_POOL)]
            if cand not in used and cand != name:
                break
        else:
            cand = "n%d" % i
        suffix = 0
        base = cand
        while cand in used or cand == name:
            suffix += 1
            cand = "%s%d" % (base, suffix)
        used.add(cand)
        out[name] = cand
    return out


def identifier_transform(code: str) -> str:
    """Rename function-local identifiers, preserving all other bytes."""
    names = _renamable(code)
    if not names:
        return code

    all_names = {t.string for t in tokenize.generate_tokens(
        io.StringIO(code).readline) if t.type == tokenize.NAME}
    table = _mapping(names, all_names)

    out: list[tokenize.TokenInfo] = []
    prev_was_dot = False
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if (tok.type == tokenize.NAME and not prev_was_dot
                and tok.string in table):
            tok = tok._replace(string=table[tok.string])
        if tok.type == tokenize.OP:
            prev_was_dot = tok.string == "."
        elif tok.type not in (tokenize.NL, tokenize.NEWLINE,
                              tokenize.INDENT, tokenize.DEDENT,
                              tokenize.COMMENT):
            prev_was_dot = False
        out.append(tok)

    renamed = tokenize.untokenize(out)
    # untokenize round-trips exact spacing only when positions are kept; verify
    # the result still parses before handing it back.
    ast.parse(renamed)
    return renamed


if __name__ == "__main__":
    sample = '''def compute_Last_Digit(A, B):
    result = 1
    if A == B:
        return 1
    elif (B - A) >= 5:
        return 0
    else:
        for i in range(A + 1, B + 1):
            result = (result * (i % 10)) % 10
    return result % 10
'''
    print(identifier_transform(sample))

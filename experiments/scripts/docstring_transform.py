"""A fourth surface axis: embedded documentation.

`comment` adds `#` lines around the code; this adds a docstring *inside* the
function body. A docstring is an expression statement whose value is discarded,
so it cannot change behaviour, but it changes what the judge reads first and how
documented the solution appears. Like `identifier`, it never appears in training.

Inserted at the token level so indentation, comments, and line structure outside
the insertion point stay byte-identical.
"""

from __future__ import annotations

import ast

# Deliberately generic. A docstring that described the algorithm would leak a
# hint about correctness; the axis must carry presentation, not evidence.
_TEXT = (
    "Return the result for the given input.",
    "Compute and return the answer.",
    "Helper that produces the required value.",
    "Perform the requested computation.",
)


def _target(tree: ast.Module):
    """The first top-level function that does not already have a docstring."""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node) is None and node.body:
                return node
    return None


def docstring_transform(code: str) -> str:
    tree = ast.parse(code)
    fn = _target(tree)
    if fn is None:
        return code

    lines = code.splitlines(keepends=True)
    first = fn.body[0]
    insert_at = first.lineno - 1          # 0-based line of the first statement
    if insert_at < 0 or insert_at > len(lines):
        return code

    # Match the indentation of the statement we are inserting above.
    ref = lines[insert_at] if insert_at < len(lines) else "    "
    indent = ref[: len(ref) - len(ref.lstrip())] or "    "

    text = _TEXT[len(code) % len(_TEXT)]
    doc = '%s"""%s"""\n' % (indent, text)

    out = lines[:insert_at] + [doc] + lines[insert_at:]
    result = "".join(out)

    # A decorator or a multi-line signature can push the body elsewhere; only
    # accept the edit when it still parses and still carries the docstring.
    try:
        new_tree = ast.parse(result)
    except SyntaxError:
        return code
    new_fn = None
    for node in new_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn.name:
            new_fn = node
            break
    if new_fn is None or ast.get_docstring(new_fn) != text:
        return code
    return result


if __name__ == "__main__":
    sample = '''def compute_Last_Digit(A, B):
    result = 1
    if A == B:
        return 1
    return result % 10
'''
    print(docstring_transform(sample))
